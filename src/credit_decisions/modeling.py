"""Model candidates, time-respecting selection, probability calibration and evaluation."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .config import SELECTION_METRICS, FeatureConfig, ModelConfig
from .features import build_preprocessor, linear_preprocessor, tree_preprocessor

LOGGER = logging.getLogger(__name__)
_EPS = 1e-6

__all__ = ["build_preprocessor", "build_estimator", "candidate_specs", "CandidateSpec",
           "ProbabilityCalibrator", "CreditRiskModel", "classification_metrics",
           "probability_metrics", "threshold_metrics", "calibration_summary",
           "select_model", "fit_final_model", "performance_by_period",
           "population_stability_index", "model_candidates", "fit_models"]


# --------------------------------------------------------------------------- candidates


def make_logistic(C: float = 1.0, **kwargs: Any) -> LogisticRegression:  # noqa: N803
    """Version-portable constructor: scikit-learn 1.10 replaced ``C`` with ``alpha = 1 / C``."""
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / C, **kwargs)
    return LogisticRegression(C=C, **kwargs)


@dataclass(frozen=True)
class CandidateSpec:
    family: str
    params: dict[str, Any]

    @property
    def label(self) -> str:
        details = ",".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.family}({details})" if details else self.family


def candidate_specs(models: ModelConfig) -> list[CandidateSpec]:
    """Expand each family's parameter grid into concrete candidates."""
    specs = []
    for family, grid in models.candidates.items():
        keys = sorted(grid)
        for values in itertools.product(*(grid[k] for k in keys)):
            specs.append(CandidateSpec(family, dict(zip(keys, values, strict=True))))
    return specs


def build_estimator(spec: CandidateSpec, features: FeatureConfig, random_state: int) -> Pipeline:
    numeric, categorical = list(features.model_numeric), list(features.model_categorical)
    if spec.family == "logistic_regression":
        pre = linear_preprocessor(numeric, categorical, features.log_transform,
                                  features.winsor_quantiles, features.min_category_frequency)
        model = make_logistic(max_iter=2000, **spec.params)
        return Pipeline([("preprocess", pre), ("model", model)])
    pre, mask = tree_preprocessor(numeric, categorical, features.high_cardinality, random_state)
    if spec.family == "hist_gradient_boosting":
        model = HistGradientBoostingClassifier(categorical_features=mask, early_stopping=False,
                                               random_state=random_state, **spec.params)
    elif spec.family == "random_forest":
        model = RandomForestClassifier(n_jobs=-1, random_state=random_state, **spec.params)
    else:
        raise ValueError(f"Unsupported model family: {spec.family}")
    return Pipeline([("preprocess", pre), ("model", model)])


def model_candidates(numeric: list[str], categorical: list[str], settings: dict[str, Any]
                     ) -> dict[str, Pipeline]:
    """Backward-compatible fixed candidates (logistic regression and random forest)."""
    seed = int(settings.get("random_state", 42))
    logistic = Pipeline([("preprocess", build_preprocessor(numeric, categorical)),
                         ("model", make_logistic(
                             max_iter=int(settings.get("logistic_max_iter", 1500))))])
    forest = Pipeline([("preprocess", build_preprocessor(numeric, categorical)),
                       ("model", RandomForestClassifier(
                           n_estimators=int(settings.get("forest_estimators", 200)),
                           min_samples_leaf=int(settings.get("forest_min_samples_leaf", 20)),
                           max_features="sqrt", n_jobs=-1, random_state=seed))])
    return {"logistic_regression": logistic, "random_forest": forest}


def fit_models(train: pd.DataFrame, validation: pd.DataFrame, features: list[str], target: str,
               candidates: dict[str, Pipeline]) -> tuple[dict[str, Pipeline], pd.DataFrame]:
    """Fit fixed candidates on train and score them on validation (backward compatible)."""
    fitted, rows = {}, []
    for name, estimator in candidates.items():
        estimator.fit(train[features], train[target].astype(int))
        scores = estimator.predict_proba(validation[features])[:, 1]
        fitted[name] = estimator
        rows.append({"model": name, **probability_metrics(validation[target], scores)})
    table = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    return fitted, table.reset_index(drop=True)


# --------------------------------------------------------------------------- calibration


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


class ProbabilityCalibrator:
    """Map raw model scores to calibrated default probabilities.

    ``sigmoid`` is Platt scaling on the logit of the raw score (two parameters; robust),
    ``isotonic`` is a monotone non-parametric map, ``none`` is the identity.
    """

    def __init__(self, method: str = "sigmoid"):
        if method not in ("sigmoid", "isotonic", "none"):
            raise ValueError(f"Unknown calibration method: {method}")
        self.method = method
        self._model: Any = None

    def fit(self, scores, y) -> ProbabilityCalibrator:
        scores, y = np.asarray(scores, dtype=float), np.asarray(y, dtype=int)
        if len(scores) != len(y) or np.unique(y).size < 2:
            raise ValueError("Calibration needs equal-length scores and both target classes.")
        if self.method == "sigmoid":
            self._model = make_logistic(C=1e6, max_iter=1000)
            self._model.fit(_logit(scores).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self._model = IsotonicRegression(y_min=_EPS, y_max=1 - _EPS, out_of_bounds="clip")
            self._model.fit(scores, y)
        return self

    def transform(self, scores) -> np.ndarray:
        scores = np.asarray(scores, dtype=float)
        if self.method == "none":
            return np.clip(scores, 0.0, 1.0)
        if self._model is None:
            raise RuntimeError("Calibrator is not fitted.")
        if self.method == "sigmoid":
            return self._model.predict_proba(_logit(scores).reshape(-1, 1))[:, 1]
        return np.asarray(self._model.predict(scores), dtype=float)

    @property
    def parameters(self) -> dict[str, float]:
        if self.method == "sigmoid" and self._model is not None:
            return {"slope": float(self._model.coef_[0, 0]),
                    "intercept": float(self._model.intercept_[0])}
        return {}


class CreditRiskModel:
    """A fitted scoring pipeline plus its calibrator: the unit that is persisted and served."""

    def __init__(self, estimator: Pipeline, calibrator: ProbabilityCalibrator,
                 features: list[str], spec: CandidateSpec):
        self.estimator = estimator
        self.calibrator = calibrator
        self.features = list(features)
        self.spec = spec

    def raw_score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(frame[self.features])[:, 1]

    def predict_pd(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of default for each row."""
        return self.calibrator.transform(self.raw_score(frame))

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        p = self.predict_pd(frame)
        return np.column_stack([1 - p, p])


# --------------------------------------------------------------------------- metrics


def _check(y_true, probabilities) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(y) != len(p) or len(y) == 0 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Labels and valid probabilities must have equal non-zero length.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary (0/1).")
    if np.unique(y).size < 2:
        raise ValueError("Both target classes must be present to calculate ranking metrics.")
    return y.astype(int), p


def expected_calibration_error(y, p, bins: int = 10) -> float:
    """Row-weighted mean |observed rate - mean predicted| over equal-count bins."""
    table = calibration_summary(y, p, bins)
    weights = table["count"] / table["count"].sum()
    return float((weights * (table["observed_default_rate"]
                             - table["mean_predicted_risk"]).abs()).sum())


def probability_metrics(y_true, probabilities, bins: int = 10) -> dict[str, float]:
    """Threshold-free ranking and calibration metrics."""
    y, p = _check(y_true, probabilities)
    auc = roc_auc_score(y, p)
    order = np.argsort(p)
    cum_bad = np.cumsum(y[order]) / y.sum()
    cum_good = np.cumsum(1 - y[order]) / (1 - y).sum()
    slope_model = make_logistic(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
    return {"roc_auc": float(auc), "gini": float(2 * auc - 1),
            "ks_statistic": float(np.max(np.abs(cum_bad - cum_good))),
            "average_precision": float(average_precision_score(y, p)),
            "log_loss": float(log_loss(y, np.clip(p, _EPS, 1 - _EPS), labels=[0, 1])),
            "brier_score": float(brier_score_loss(y, p)),
            "expected_calibration_error": expected_calibration_error(y, p, bins),
            "calibration_slope": float(slope_model.coef_[0, 0]),
            "calibration_intercept": float(slope_model.intercept_[0]),
            "mean_predicted_pd": float(p.mean()), "observed_default_rate": float(y.mean()),
            "rows": int(len(y))}


def threshold_metrics(y_true, probabilities, threshold) -> dict[str, float]:
    """Metrics for flagging loans as high-risk when PD >= threshold (scalar or per-loan)."""
    y, p = _check(y_true, probabilities)
    t = np.broadcast_to(np.asarray(threshold, dtype=float), p.shape)
    if ((t < 0) | (t > 1)).any():
        raise ValueError("Classification threshold must be between 0 and 1.")
    flagged = (p >= t).astype(int)
    return {"flagged_rate": float(flagged.mean()),
            "precision": float(precision_score(y, flagged, zero_division=0)),
            "recall": float(recall_score(y, flagged, zero_division=0)),
            "f1": float(f1_score(y, flagged, zero_division=0)),
            "default_rate_not_flagged": float(y[flagged == 0].mean()) if (flagged == 0).any()
            else 0.0}


def classification_metrics(y_true, probabilities, threshold=None) -> dict[str, float]:
    """Probability metrics, plus threshold metrics when a decision threshold is supplied.

    There is deliberately no default threshold: a fixed 0.5 cut-off is meaningless for a
    minority-class default model whose decisions are made at an economic break-even PD.
    """
    metrics = probability_metrics(y_true, probabilities)
    if threshold is not None:
        metrics.update(threshold_metrics(y_true, probabilities, threshold))
    return metrics


def calibration_summary(y_true, probabilities, bins: int = 10) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": np.asarray(y_true, dtype=int),
                          "probability": np.asarray(probabilities, dtype=float)})
    q = max(1, min(bins, frame["probability"].nunique()))
    frame["bin"] = pd.qcut(frame["probability"], q=q, duplicates="drop")
    table = frame.groupby("bin", observed=True).agg(
        count=("actual", "size"), mean_predicted_risk=("probability", "mean"),
        observed_default_rate=("actual", "mean")).reset_index()
    table["bin"] = table["bin"].astype(str)
    return table


def crossfit_recalibrated(y, scores, method: str, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Out-of-fold calibrated probabilities within one sample (for fair model selection)."""
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    if method == "none":
        return np.clip(scores, 0, 1)
    out = np.empty_like(scores)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_idx, apply_idx in splitter.split(scores, y):
        out[apply_idx] = ProbabilityCalibrator(method).fit(scores[fit_idx],
                                                           y[fit_idx]).transform(
            scores[apply_idx])
    return out


# --------------------------------------------------------------------------- selection


@dataclass
class SelectionResult:
    comparison: pd.DataFrame
    winner: CandidateSpec
    train_fitted: Pipeline
    validation_scores: np.ndarray


def select_model(train: pd.DataFrame, validation: pd.DataFrame, target: str,
                 features: FeatureConfig, models: ModelConfig) -> SelectionResult:
    """Fit every candidate on train; rank on validation only. The test set is never seen."""
    y_train, y_val = train[target].to_numpy(int), validation[target].to_numpy(int)
    cols = features.model_features
    rows, best = [], None
    higher_better = SELECTION_METRICS[models.selection_metric]
    for spec in candidate_specs(models):
        estimator = build_estimator(spec, features, models.random_state)
        estimator.fit(train[cols], y_train)
        scores = estimator.predict_proba(validation[cols])[:, 1]
        recal = crossfit_recalibrated(y_val, scores, models.calibration,
                                      seed=models.random_state)
        row = {"model": spec.label, "family": spec.family,
               **{f"raw_{k}": v for k, v in probability_metrics(y_val, scores).items()
                  if k not in ("rows", "observed_default_rate")},
               "brier_recalibrated": float(brier_score_loss(y_val, recal)),
               "log_loss_recalibrated": float(log_loss(y_val, np.clip(recal, _EPS, 1 - _EPS),
                                                       labels=[0, 1]))}
        row["roc_auc"], row["average_precision"] = row["raw_roc_auc"], row["raw_average_precision"]
        rows.append(row)
        value = row[models.selection_metric]
        if best is None or (value > best[0] if higher_better else value < best[0]):
            best = (value, spec, estimator, scores)
        LOGGER.info("Validated %s: %s=%.5f", spec.label, models.selection_metric, value)
    comparison = pd.DataFrame(rows).sort_values(models.selection_metric,
                                                ascending=not higher_better)
    comparison.insert(1, "selected", comparison["model"] == best[1].label)
    return SelectionResult(comparison.reset_index(drop=True), best[1], best[2], best[3])


def fit_final_model(selection: SelectionResult, train: pd.DataFrame, validation: pd.DataFrame,
                    target: str, features: FeatureConfig, models: ModelConfig
                    ) -> CreditRiskModel:
    """Calibrate on validation; optionally refit the scorer on all development data.

    The calibrator is always learned from out-of-time scores (train-fitted model applied to
    validation). With ``refit_on_development`` the scoring pipeline is then refitted on
    train + validation with the selected hyperparameters and the same calibration map is
    applied. This resembles ``CalibratedClassifierCV(ensemble=False)`` but uses a single
    out-of-time split, so the map is an approximation for the refitted scorer.
    """
    calibrator = ProbabilityCalibrator(models.calibration).fit(
        selection.validation_scores, validation[target].to_numpy(int))
    estimator = selection.train_fitted
    if models.refit_on_development:
        development = pd.concat([train, validation], ignore_index=True)
        estimator = clone(build_estimator(selection.winner, features, models.random_state))
        estimator.fit(development[features.model_features], development[target].to_numpy(int))
    return CreditRiskModel(estimator, calibrator, features.model_features, selection.winner)


# --------------------------------------------------------------------------- stability


def performance_by_period(frame: pd.DataFrame, probabilities, target: str, date_column: str,
                          frequency: str = "Q", partition: str | None = None) -> pd.DataFrame:
    data = pd.DataFrame({"period": frame[date_column].dt.to_period(frequency).astype(str),
                         "y": frame[target].to_numpy(int),
                         "p": np.asarray(probabilities, dtype=float)})
    rows = []
    for period, part in data.groupby("period", sort=True):
        row = {"period": period, "rows": len(part), "observed_default_rate": part.y.mean(),
               "mean_predicted_pd": part.p.mean(), "brier_score": brier_score_loss(part.y, part.p)}
        row["roc_auc"] = roc_auc_score(part.y, part.p) if part.y.nunique() == 2 else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    if partition is not None:
        table.insert(0, "partition", partition)
    return table


def bootstrap_metrics(y_true, probabilities, resamples: int, confidence: float, seed: int
                      ) -> pd.DataFrame:
    """Percentile bootstrap intervals (loan-level resampling) for headline metrics.

    Loans from the same month share economic conditions, so loan-level resampling understates
    uncertainty about performance in a *different* period; see performance_by_period.
    """
    y, p = _check(y_true, probabilities)
    functions = {"roc_auc": roc_auc_score, "average_precision": average_precision_score,
                 "brier_score": brier_score_loss}
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in functions}
    for _ in range(resamples):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        for name, fn in functions.items():
            draws[name].append(fn(y[idx], p[idx]))
    alpha = (1 - confidence) / 2
    rows = []
    for name, fn in functions.items():
        values = np.asarray(draws[name])
        rows.append({"metric": name, "estimate": float(fn(y, p)),
                     "ci_lower": float(np.quantile(values, alpha)) if len(values) else np.nan,
                     "ci_upper": float(np.quantile(values, 1 - alpha)) if len(values) else np.nan,
                     "resamples": int(len(values))})
    return pd.DataFrame(rows)


def population_stability_index(expected, actual, bins: int = 10) -> float:
    """PSI of a score distribution, with bin edges from ``expected`` quantiles."""
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
