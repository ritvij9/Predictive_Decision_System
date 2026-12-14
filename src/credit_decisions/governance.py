"""Fairness-related diagnostics focused on geographic proxy risk.

The dataset carries no protected attributes (race, sex, age, ...), so disparate impact on
protected groups cannot be measured here. Geography (state, 3-digit ZIP) is a well-known
proxy for protected characteristics in US lending, so this module measures (a) how much
predictive signal the model draws from geography, (b) how many decisions geography changes,
and (c) how outcomes vary across geographic segments.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from .config import FeatureConfig, ModelConfig
from .decision import APPROVE, REVIEW
from .modeling import (
    CandidateSpec,
    CreditRiskModel,
    ProbabilityCalibrator,
    build_estimator,
    crossfit_recalibrated,
    probability_metrics,
)


def _fit_variant(spec: CandidateSpec, features: FeatureConfig, models: ModelConfig,
                 train: pd.DataFrame, validation: pd.DataFrame, target: str
                 ) -> tuple[CreditRiskModel, dict[str, float]]:
    estimator = build_estimator(spec, features, models.random_state)
    estimator.fit(train[features.model_features], train[target].to_numpy(int))
    scores = estimator.predict_proba(validation[features.model_features])[:, 1]
    y_val = validation[target].to_numpy(int)
    recal = crossfit_recalibrated(y_val, scores, models.calibration, seed=models.random_state)
    metrics = probability_metrics(y_val, scores)
    metrics = {"roc_auc": metrics["roc_auc"], "average_precision": metrics["average_precision"],
               "brier_recalibrated": float(brier_score_loss(y_val, recal))}
    calibrator = ProbabilityCalibrator(models.calibration).fit(scores, y_val)
    return CreditRiskModel(estimator, calibrator, features.model_features, spec), metrics


def geographic_ablation(spec: CandidateSpec, features: FeatureConfig, models: ModelConfig,
                        train: pd.DataFrame, validation: pd.DataFrame, target: str
                        ) -> tuple[pd.DataFrame, dict[str, CreditRiskModel]]:
    """Validation metrics with and without geographic features, and geography alone.

    Returns the table and the calibrated variant models (fit on train, calibrated on
    validation) keyed by variant name, for decision-flip analysis.
    """
    with_geo = replace(features, use_geographic=True)
    without_geo = features.without_geography()
    geo_only = replace(features,
                       numeric=tuple(c for c in features.numeric if c in features.geographic),
                       categorical=tuple(c for c in features.categorical
                                         if c in features.geographic),
                       log_transform=(), use_geographic=True)
    rows, fitted = [], {}
    for name, variant in (("with_geography", with_geo), ("without_geography", without_geo),
                          ("geography_only", geo_only)):
        if not variant.model_features:
            continue
        model, metrics = _fit_variant(spec, variant, models, train, validation, target)
        rows.append({"variant": name, "features": ", ".join(variant.model_features), **metrics})
        fitted[name] = model
    table = pd.DataFrame(rows)
    table.insert(1, "evaluated_on", "validation")
    return table, fitted


def decision_flip_rate(decisions_a, decisions_b) -> dict[str, float]:
    a, b = np.asarray(decisions_a, dtype=object), np.asarray(decisions_b, dtype=object)
    approve_a, approve_b = a == APPROVE, b == APPROVE
    return {"decision_changed_rate": float((a != b).mean()),
            "approved_only_with_geography": float((approve_a & ~approve_b).mean()),
            "approved_only_without_geography": float((~approve_a & approve_b).mean())}


def segment_decision_report(segments, decisions, y, pd_, min_size: int) -> pd.DataFrame:
    """Decision and outcome rates by segment (segments below ``min_size`` are pooled)."""
    data = pd.DataFrame({"segment": np.asarray(segments, dtype=object),
                         "decision": np.asarray(decisions, dtype=object),
                         "y": np.asarray(y, dtype=int), "pd": np.asarray(pd_, dtype=float)})
    sizes = data["segment"].value_counts()
    small = sizes[sizes < min_size].index
    segment = data["segment"].astype(object)
    segment = segment.where(~segment.isin(small), "__pooled_small_segments__")
    data["segment"] = segment.where(segment.notna(), "__missing__").astype(str)
    grouped = data.groupby("segment")
    table = pd.DataFrame({
        "applications": grouped.size(),
        "approval_rate": grouped["decision"].apply(lambda s: (s == APPROVE).mean()),
        "review_rate": grouped["decision"].apply(lambda s: (s == REVIEW).mean()),
        "mean_predicted_pd": grouped["pd"].mean(),
        "observed_default_rate": grouped["y"].mean(),
    })
    approved = data[data["decision"] == APPROVE].groupby("segment")["y"].mean()
    table["default_rate_among_approved"] = approved.reindex(table.index)
    named = ~table.index.str.startswith("__")
    highest = table.loc[named, "approval_rate"].max() if named.any() else np.nan
    # Ratios compare named segments only; pooled/missing groups get no ratio.
    table["approval_rate_ratio_to_highest"] = np.where(
        named, table["approval_rate"] / highest if highest else np.nan, np.nan)
    return table.reset_index().sort_values("approval_rate").reset_index(drop=True)


def disparity_summary(table: pd.DataFrame, floor: float) -> dict[str, object]:
    named = table[~table["segment"].str.startswith("__")]
    if named.empty:
        return {"segments_evaluated": 0}
    below = named[named["approval_rate_ratio_to_highest"] < floor]
    return {"segments_evaluated": int(len(named)),
            "min_approval_rate": float(named["approval_rate"].min()),
            "max_approval_rate": float(named["approval_rate"].max()),
            "min_to_max_approval_ratio": float(named["approval_rate"].min()
                                               / named["approval_rate"].max())
            if named["approval_rate"].max() > 0 else None,
            "ratio_floor": floor,
            "segments_below_floor": below["segment"].tolist()}
