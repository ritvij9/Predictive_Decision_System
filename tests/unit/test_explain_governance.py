import numpy as np
import pandas as pd
import pytest
from helpers import fast_settings

from credit_decisions.data import load_dataset, temporal_partitions
from credit_decisions.decision import APPROVE, DECLINE, REVIEW
from credit_decisions.explain import (
    linear_coefficients,
    permutation_importance,
    reason_codes,
    reference_profile,
    risk_contributions,
)
from credit_decisions.governance import (
    decision_flip_rate,
    disparity_summary,
    geographic_ablation,
    segment_decision_report,
)
from credit_decisions.modeling import CandidateSpec, select_model
from credit_decisions.synthetic import make_loans


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    s = fast_settings(**{"models.candidates": {"logistic_regression": {"C": [1.0]}},
                         "models.refit_on_development": False})
    path = tmp_path_factory.mktemp("e") / "loans.csv"
    make_loans(n=12000, seed=9).to_csv(path, index=False)
    frame, _ = load_dataset(path, s)
    parts = temporal_partitions(frame, s.split, "issue_d", "Default")
    selection = select_model(parts.train, parts.validation, "Default", s.features, s.models)
    from credit_decisions.modeling import fit_final_model

    model = fit_final_model(selection, parts.train, parts.validation, "Default", s.features,
                            s.models)
    return s, parts, model


def test_reference_profile_uses_training_medians_and_modes(fitted):
    s, parts, _ = fitted
    ref = reference_profile(parts.train, s.features.model_numeric, s.features.model_categorical)
    assert ref["fico_n"] == parts.train["fico_n"].median()
    assert ref["purpose"] == "debt_consolidation"
    empty = reference_profile(pd.DataFrame({"c": [np.nan]}), [], ["c"])
    assert np.isnan(empty["c"])


def test_reason_codes_point_at_the_risk_driver(fitted):
    s, parts, model = fitted
    ref = reference_profile(parts.train, s.features.model_numeric, s.features.model_categorical)
    applicant = parts.test.head(1).copy()
    for col, value in ref.items():
        applicant[col] = value
    risky = applicant.copy()
    risky["fico_n"] = 630.0  # far below the typical applicant
    contributions = risk_contributions(model, pd.concat([applicant, risky]), ref)
    assert contributions.iloc[0].abs().max() < 1e-9  # the reference applicant has no reasons
    assert contributions.iloc[1]["fico_n"] > 0.05
    codes = reason_codes(contributions, s.governance.reason_text, top_k=2)
    assert codes.iloc[1]["reason_1"] == s.governance.reason_text["fico_n"]
    assert codes.iloc[0]["reason_1"] == ""
    assert codes.iloc[0]["reason_1_pd_impact"] == 0.0


def test_permutation_importance_and_coefficients(fitted):
    _, parts, model = fitted
    sample = parts.test.head(2000)
    table = permutation_importance(model, sample, sample["Default"], repeats=1, seed=0)
    assert table.iloc[0]["feature"] == "fico_n"
    assert len(table) == len(model.features)
    coefs = linear_coefficients(model)
    assert {"term", "coefficient", "odds_ratio"} <= set(coefs.columns)
    model.spec = CandidateSpec("random_forest", {})
    try:
        assert linear_coefficients(model) is None
    finally:
        model.spec = CandidateSpec("logistic_regression", {"C": 1.0})


def test_geographic_ablation_variants(fitted):
    s, parts, _ = fitted
    spec = CandidateSpec("logistic_regression", {"C": 1.0})
    table, variants = geographic_ablation(spec, s.features, s.models, parts.train,
                                          parts.validation, "Default")
    assert table["variant"].tolist() == ["with_geography", "without_geography", "geography_only"]
    assert (table["evaluated_on"] == "validation").all()
    assert "zip_code" in variants["with_geography"].features
    assert "zip_code" not in variants["without_geography"].features
    geo_only = table.set_index("variant").loc["geography_only", "roc_auc"]
    assert geo_only < table.set_index("variant").loc["without_geography", "roc_auc"]


def test_segment_report_pools_small_segments_and_measures_disparity():
    segments = ["CA"] * 600 + ["NY"] * 600 + ["WY"] * 10
    decisions = [APPROVE] * 400 + [DECLINE] * 200 + [APPROVE] * 200 + [REVIEW] * 400 \
        + [APPROVE] * 10
    y = np.zeros(1210, dtype=int)
    table = segment_decision_report(segments, decisions, y, np.full(1210, 0.1), min_size=500)
    rates = table.set_index("segment")["approval_rate"]
    assert rates["CA"] == pytest.approx(2 / 3)
    assert rates["NY"] == pytest.approx(1 / 3)
    assert "__pooled_small_segments__" in rates.index
    summary = disparity_summary(table, 0.8)
    assert summary["segments_below_floor"] == ["NY"]
    assert summary["min_to_max_approval_ratio"] == pytest.approx(0.5)
    assert disparity_summary(table[table.segment.str.startswith("__")], 0.8) == {
        "segments_evaluated": 0}


def test_decision_flip_rate():
    result = decision_flip_rate([APPROVE, APPROVE, DECLINE, DECLINE],
                                [APPROVE, DECLINE, APPROVE, DECLINE])
    assert result == {"decision_changed_rate": 0.5, "approved_only_with_geography": 0.25,
                      "approved_only_without_geography": 0.25}


def test_reason_text_states_actual_direction_even_for_non_monotone_effects():
    # Synthetic contributions where a HIGH value and a LOW value both raise risk (non-monotone):
    # the wording must follow the applicant's data, never a fixed "higher than typical" phrase.
    contributions = pd.DataFrame({"dti_n": [0.05, 0.04, 0.03], "purpose": [0.0, 0.02, 0.0],
                                  "fico_n": [0.0, 0.0, 0.02]})
    values = pd.DataFrame({"dti_n": [30.0, 5.0, np.nan], "purpose": ["car", "small_business",
                                                                     "car"],
                           "fico_n": [700.0, 700.0, 707.0]})
    reference = {"dti_n": 14.0, "purpose": "debt_consolidation", "fico_n": 707.0}
    text = {"dti_n": "Debt-to-income ratio", "purpose": "Stated loan purpose",
            "fico_n": "Credit score"}
    codes = reason_codes(contributions, text, top_k=2, values=values, reference=reference)
    assert codes.loc[0, "reason_1"] == "Debt-to-income ratio (above typical applicant)"
    assert codes.loc[1, "reason_1"] == "Debt-to-income ratio (below typical applicant)"
    assert codes.loc[1, "reason_2"] == "Stated loan purpose: small_business"
    assert codes.loc[2, "reason_1"] == "Debt-to-income ratio (not provided)"
    assert codes.loc[2, "reason_2"] == "Credit score"  # equal to the reference value


def test_reason_codes_never_contradict_values_on_fitted_model(fitted):
    s, parts, model = fitted
    ref = reference_profile(parts.train, s.features.model_numeric, s.features.model_categorical)
    sample = parts.test.head(1500)
    codes = reason_codes(risk_contributions(model, sample, ref), s.governance.reason_text,
                         top_k=4, values=sample, reference=ref)
    for col in ("fico_n", "dti_n", "revenue"):
        label = s.governance.reason_text[col]
        for rank in range(1, 5):
            above = codes[f"reason_{rank}"] == f"{label} (above typical applicant)"
            below = codes[f"reason_{rank}"] == f"{label} (below typical applicant)"
            assert (sample.loc[above, col] > ref[col]).all()
            assert (sample.loc[below, col] < ref[col]).all()
