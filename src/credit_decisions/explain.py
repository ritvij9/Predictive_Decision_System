"""Global model explanations and applicant-level reason codes.

Reason codes use a model-agnostic counterfactual: for each feature, replace the applicant's
value with a reference value (the training median or most common category) and measure how
much the calibrated PD falls. Features whose actual values raise PD the most are reported.
This is an explanation aid, not a legally validated adverse-action notice.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .modeling import CreditRiskModel


def reference_profile(frame: pd.DataFrame, numeric, categorical) -> dict[str, object]:
    """Typical-applicant values learned from training data."""
    profile: dict[str, object] = {}
    for col in numeric:
        profile[col] = float(frame[col].median())
    for col in categorical:
        mode = frame[col].mode(dropna=True)
        profile[col] = mode.iloc[0] if not mode.empty else np.nan
    return profile


def risk_contributions(model: CreditRiskModel, frame: pd.DataFrame,
                       reference: dict[str, object]) -> pd.DataFrame:
    """PD(actual) - PD(feature set to reference), per applicant and feature."""
    base = model.predict_pd(frame)
    contributions = {}
    for col in model.features:
        counterfactual = frame[model.features].copy()
        counterfactual[col] = reference[col]
        if counterfactual[col].dtype == object or isinstance(reference[col], str):
            counterfactual[col] = counterfactual[col].astype(object)
        contributions[col] = base - model.predict_pd(counterfactual)
    return pd.DataFrame(contributions, index=frame.index)


def _describe(label: str, value: object, reference: object) -> str:
    """Factual reason text: the direction of a numeric value relative to the typical
    applicant, or the category itself. The model need not be monotone, so a fixed phrase
    such as "higher than typical" could contradict the applicant's actual data."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return f"{label} (not provided)"
    if isinstance(value, int | float | np.number) and isinstance(reference, int | float):
        if value > reference:
            return f"{label} (above typical applicant)"
        if value < reference:
            return f"{label} (below typical applicant)"
        return label
    return f"{label}: {value}"


def reason_codes(contributions: pd.DataFrame, text: dict[str, str], top_k: int = 4,
                 minimum_delta: float = 0.001, values: pd.DataFrame | None = None,
                 reference: dict[str, object] | None = None) -> pd.DataFrame:
    """Top-k risk-increasing features per applicant, as readable reason statements.

    When ``values`` and ``reference`` are given, each statement states the applicant's actual
    position (above/below the typical applicant, or the category value).
    """
    scores = contributions.to_numpy()
    names = np.asarray(contributions.columns)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
    describe = values is not None and reference is not None
    rows = []
    for i in range(len(scores)):
        row = {}
        for rank, j in enumerate(order[i], start=1):
            if scores[i, j] >= minimum_delta:
                label = text.get(names[j], names[j])
                if describe:
                    label = _describe(label, values.iloc[i][names[j]], reference.get(names[j]))
                row[f"reason_{rank}"] = label
                row[f"reason_{rank}_pd_impact"] = round(float(scores[i, j]), 4)
            else:
                row[f"reason_{rank}"] = ""
                row[f"reason_{rank}_pd_impact"] = 0.0
        rows.append(row)
    return pd.DataFrame(rows, index=contributions.index)


def permutation_importance(model: CreditRiskModel, frame: pd.DataFrame, y, repeats: int = 3,
                           seed: int = 0) -> pd.DataFrame:
    """Mean drop in ROC-AUC when each feature is shuffled (model-agnostic, validation data)."""
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    baseline = roc_auc_score(y, model.predict_pd(frame))
    rows = []
    for col in model.features:
        drops = []
        for _ in range(repeats):
            shuffled = frame[model.features].copy()
            shuffled[col] = shuffled[col].to_numpy()[rng.permutation(len(shuffled))]
            drops.append(baseline - roc_auc_score(y, model.predict_pd(shuffled)))
        rows.append({"feature": col, "auc_drop_mean": float(np.mean(drops)),
                     "auc_drop_std": float(np.std(drops))})
    table = pd.DataFrame(rows).sort_values("auc_drop_mean", ascending=False)
    table["baseline_auc"] = baseline
    return table.reset_index(drop=True)


def linear_coefficients(model: CreditRiskModel) -> pd.DataFrame | None:
    """Standardized log-odds coefficients when the selected scorer is logistic regression."""
    if model.spec.family != "logistic_regression":
        return None
    pre, clf = model.estimator.named_steps["preprocess"], model.estimator.named_steps["model"]
    table = pd.DataFrame({"term": pre.get_feature_names_out(), "coefficient": clf.coef_[0]})
    table["odds_ratio"] = np.exp(table["coefficient"])
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index
                         ).reset_index(drop=True)
