import numpy as np
import pandas as pd
import pytest
from helpers import fast_settings
from sklearn.linear_model import LogisticRegression

from credit_decisions.data import load_dataset, temporal_partitions
from credit_decisions.features import (
    QuantileClipper,
    build_preprocessor,
    linear_preprocessor,
    make_target_encoder,
    tree_preprocessor,
)
from credit_decisions.modeling import (
    CandidateSpec,
    CreditRiskModel,
    ProbabilityCalibrator,
    bootstrap_metrics,
    build_estimator,
    calibration_summary,
    candidate_specs,
    classification_metrics,
    crossfit_recalibrated,
    expected_calibration_error,
    fit_final_model,
    fit_models,
    make_logistic,
    model_candidates,
    performance_by_period,
    population_stability_index,
    probability_metrics,
    select_model,
    threshold_metrics,
)

FEATURES = ["revenue", "dti_n", "loan_amnt", "fico_n", "experience_c", "emp_length", "purpose",
            "home_ownership_n", "addr_state", "zip_code"]


@pytest.fixture(scope="module")
def partitions(tmp_path_factory):
    from credit_decisions.synthetic import make_loans

    s = fast_settings()
    path = tmp_path_factory.mktemp("m") / "loans.csv"
    make_loans(n=12000, seed=5).to_csv(path, index=False)
    frame, _ = load_dataset(path, s)
    return s, temporal_partitions(frame, s.split, "issue_d", "Default")


# ----------------------------------------------------------------------------- metrics


def test_metrics_are_bounded_and_threshold_free_by_default():
    metrics = classification_metrics([0, 1, 0, 1], [0.1, 0.8, 0.3, 0.7])
    assert 0 <= metrics["roc_auc"] <= 1
    assert 0 <= metrics["brier_score"] <= 1
    assert metrics["gini"] == pytest.approx(2 * metrics["roc_auc"] - 1)
    assert "precision" not in metrics  # no silent 0.5 threshold


def test_threshold_metrics_with_scalar_and_per_loan_thresholds():
    y, p = [0, 1, 0, 1], [0.1, 0.25, 0.3, 0.7]
    flat = threshold_metrics(y, p, 0.2)
    assert flat["flagged_rate"] == 0.75
    assert flat["recall"] == 1.0
    per_loan = threshold_metrics(y, p, [0.05, 0.3, 0.5, 0.5])
    assert per_loan["flagged_rate"] == 0.5
    assert per_loan["precision"] == 0.5
    with pytest.raises(ValueError, match="between 0 and 1"):
        threshold_metrics(y, p, 1.5)
    assert "f1" in classification_metrics(y, p, threshold=0.2)


@pytest.mark.parametrize(("y", "p", "message"), [
    ([0, 1], [0.2, 1.2], "valid probabilities"),
    ([0, 2], [0.2, 0.3], "binary"),
    ([1, 1], [0.2, 0.3], "Both target classes"),
    ([0, 1], [0.2], "equal non-zero length"),
])
def test_invalid_metric_inputs_rejected(y, p, message):
    with pytest.raises(ValueError, match=message):
        probability_metrics(y, p)


def test_calibration_metrics_detect_miscalibration():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.05, 0.5, 20000)
    y = rng.binomial(1, p_true)
    good = probability_metrics(y, p_true)
    bad = probability_metrics(y, p_true * 0.5)
    assert good["expected_calibration_error"] < 0.01 < bad["expected_calibration_error"]
    assert abs(good["calibration_slope"] - 1) < 0.1
    assert bad["calibration_intercept"] > 0.3
    summary = calibration_summary(y, p_true, bins=5)
    assert summary["count"].sum() == len(y)
    assert len(summary) == 5
    assert expected_calibration_error(y, p_true) == pytest.approx(
        good["expected_calibration_error"])


def test_calibration_summary_has_counts(sample_frame):
    summary = calibration_summary(sample_frame.Default, np.linspace(.01, .99, len(sample_frame)))
    assert summary["count"].sum() == len(sample_frame)


def test_bootstrap_metrics_interval_contains_estimate():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 2000)
    y = rng.binomial(1, p)
    table = bootstrap_metrics(y, p, resamples=60, confidence=0.9, seed=2).set_index("metric")
    for metric in ("roc_auc", "brier_score", "average_precision"):
        row = table.loc[metric]
        assert row.ci_lower <= row.estimate <= row.ci_upper
        assert row.resamples == 60


def test_population_stability_index():
    rng = np.random.default_rng(3)
    a = rng.normal(0, 1, 5000)
    assert population_stability_index(a, rng.normal(0, 1, 5000)) < 0.02
    assert population_stability_index(a, rng.normal(1, 1, 5000)) > 0.25


def test_performance_by_period_groups_months():
    frame = pd.DataFrame({"issue_d": pd.to_datetime(["2015-01-01"] * 4 + ["2015-02-01"] * 4),
                          "Default": [0, 1, 0, 1, 0, 0, 0, 0]})
    table = performance_by_period(frame, np.full(8, 0.3), "Default", "issue_d", "M", "test")
    assert table["period"].tolist() == ["2015-01", "2015-02"]
    assert np.isnan(table.loc[1, "roc_auc"])
    assert table.loc[0, "partition"] == "test"


# ----------------------------------------------------------------------------- calibration


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_calibrator_repairs_shifted_probabilities(method):
    rng = np.random.default_rng(4)
    p_true = rng.uniform(0.02, 0.6, 30000)
    y = rng.binomial(1, p_true)
    raw = np.clip(p_true * 0.6 + 0.1, 0, 1)
    calibrated = ProbabilityCalibrator(method).fit(raw, y).transform(raw)
    assert expected_calibration_error(y, calibrated) < expected_calibration_error(y, raw) / 3


def test_calibrator_identity_and_errors():
    assert np.allclose(ProbabilityCalibrator("none").transform([0.2, 1.3]), [0.2, 1.0])
    with pytest.raises(ValueError, match="Unknown calibration"):
        ProbabilityCalibrator("beta")
    with pytest.raises(RuntimeError):
        ProbabilityCalibrator("sigmoid").transform([0.1])
    with pytest.raises(ValueError, match="both target classes"):
        ProbabilityCalibrator("sigmoid").fit([0.1, 0.2], [0, 0])
    fitted = ProbabilityCalibrator("sigmoid").fit([0.1, 0.2, 0.7, 0.9], [0, 0, 1, 1])
    assert set(fitted.parameters) == {"slope", "intercept"}
    assert ProbabilityCalibrator("isotonic").parameters == {}


def test_crossfit_recalibrated_is_out_of_fold():
    rng = np.random.default_rng(5)
    scores = rng.uniform(0, 1, 1000)
    y = rng.binomial(1, scores)
    out = crossfit_recalibrated(y, scores, "sigmoid", folds=5, seed=0)
    assert out.shape == scores.shape
    assert ((out > 0) & (out < 1)).all()
    assert np.array_equal(crossfit_recalibrated(y, scores, "none"), scores)


def test_make_logistic_is_portable():
    model = make_logistic(C=0.5, max_iter=50)
    params = model.get_params()
    if "alpha" in LogisticRegression().get_params():
        assert params["alpha"] == pytest.approx(2.0)
    else:
        assert params["C"] == pytest.approx(0.5)


# ----------------------------------------------------------------------------- features


def test_quantile_clipper_learns_bounds_from_fit_data_only():
    train = pd.DataFrame({"x": np.arange(1000, dtype=float)})
    clipper = QuantileClipper(0.01, 0.99).fit(train)
    out = clipper.transform(pd.DataFrame({"x": [-1e9, 500.0, 1e9]}))
    assert out[0, 0] == pytest.approx(np.quantile(train.x, 0.01))
    assert out[2, 0] == pytest.approx(np.quantile(train.x, 0.99))
    assert list(clipper.get_feature_names_out()) == ["x"]
    assert list(QuantileClipper().fit(np.ones((3, 2))).get_feature_names_out()) == ["x0", "x1"]
    with pytest.raises(ValueError, match="columns"):
        clipper.transform(np.ones((2, 2)))
    with pytest.raises(ValueError, match="Quantiles"):
        QuantileClipper(0.9, 0.1).fit(train)


def test_preprocessor_handles_missing_and_unseen_categories(sample_frame):
    pre = build_preprocessor(FEATURES[:5], FEATURES[5:])
    transformed = pre.fit_transform(sample_frame[FEATURES])
    assert transformed.shape[0] == len(sample_frame)
    unseen = sample_frame[FEATURES].head(3).copy()
    unseen["purpose"] = "never_seen"
    unseen["fico_n"] = np.nan
    assert pre.transform(unseen).shape[0] == 3


def test_linear_and_tree_preprocessors(sample_frame):
    y = sample_frame["Default"]
    lin = linear_preprocessor(["revenue", "fico_n"], ["purpose"], ["revenue"])
    assert "log_numeric__revenue" in set(lin.fit(sample_frame, y).get_feature_names_out())
    tree, mask = tree_preprocessor(["fico_n"], ["purpose", "zip_code"], ["zip_code"], 0)
    out = tree.fit_transform(sample_frame, y)
    assert out.shape == (len(sample_frame), 3)
    assert mask == [False, True, False]
    assert make_target_encoder(0) is not None


# ----------------------------------------------------------------------------- selection


def test_candidate_specs_expand_grid():
    s = fast_settings()
    specs = candidate_specs(s.models)
    assert len(specs) == 4
    assert CandidateSpec("x", {"b": 1, "a": 2}).label == "x(a=2,b=1)"


@pytest.mark.parametrize("family", ["logistic_regression", "hist_gradient_boosting",
                                    "random_forest"])
def test_every_family_trains_and_predicts(partitions, family):
    s, parts = partitions
    params = {"logistic_regression": {"C": 1.0},
              "hist_gradient_boosting": {"max_iter": 20},
              "random_forest": {"n_estimators": 10, "max_depth": 4}}[family]
    model = build_estimator(CandidateSpec(family, params), s.features, 0)
    model.fit(parts.train[s.features.model_features], parts.train["Default"])
    p = model.predict_proba(parts.validation[s.features.model_features])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    with pytest.raises(ValueError, match="Unsupported"):
        build_estimator(CandidateSpec("svm", {}), s.features, 0)


def test_select_model_uses_validation_and_refits(partitions):
    s, parts = partitions
    selection = select_model(parts.train, parts.validation, "Default", s.features, s.models)
    table = selection.comparison
    assert table["selected"].sum() == 1
    assert table.iloc[0]["selected"]  # sorted best first
    assert table["brier_recalibrated"].is_monotonic_increasing
    model = fit_final_model(selection, parts.train, parts.validation, "Default", s.features,
                            s.models)
    assert isinstance(model, CreditRiskModel)
    proba = model.predict_proba(parts.test)
    assert proba.shape == (len(parts.test), 2)
    assert np.allclose(proba.sum(axis=1), 1)
    # Refit model differs from the train-only model it was selected as
    assert model.estimator is not selection.train_fitted


def test_select_model_maximizes_auc_when_configured(partitions):
    s, parts = partitions
    s2 = fast_settings(**{"models.selection_metric": "roc_auc",
                          "models.refit_on_development": False})
    selection = select_model(parts.train, parts.validation, "Default", s2.features, s2.models)
    assert selection.comparison["roc_auc"].is_monotonic_decreasing
    model = fit_final_model(selection, parts.train, parts.validation, "Default", s2.features,
                            s2.models)
    assert model.estimator is selection.train_fitted


def test_legacy_candidates_still_work(sample_frame):
    train, validation = sample_frame.iloc[:400], sample_frame.iloc[400:]
    numeric, categorical = FEATURES[:5], FEATURES[5:]
    candidates = model_candidates(numeric, categorical, {"random_state": 4,
                                                         "logistic_max_iter": 200,
                                                         "forest_estimators": 10,
                                                         "forest_min_samples_leaf": 5})
    models, scores = fit_models(train, validation, FEATURES, "Default", candidates)
    assert set(models) == {"logistic_regression", "random_forest"}
    assert scores["average_precision"].between(0, 1).all()
