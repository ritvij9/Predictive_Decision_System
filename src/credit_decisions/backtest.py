"""Rolling-origin backtest: how the selected model design performs across time periods.

For each origin month T, the selected model family and hyperparameters are re-trained using
only loans whose outcomes were observable at T (issued at least ``label_embargo_months``
before T), calibrated on the most recent part of that data, and evaluated on the loans issued
in ``[T, T + window)``. The design is fixed in advance (selected once on validation), so the
backtest measures stability; it is never used to choose anything.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import clone

from .config import Settings
from .data import months_before, row_boundary
from .modeling import CandidateSpec, ProbabilityCalibrator, build_estimator, probability_metrics

LOGGER = logging.getLogger(__name__)


def rolling_origin_backtest(frame: pd.DataFrame, settings: Settings, spec: CandidateSpec,
                            origins: list[str], window_months: int = 3) -> pd.DataFrame:
    d, split, f, m = settings.data, settings.split, settings.features, settings.models
    dates = frame[d.date_column]
    maturity_cutoff = months_before(split.observation_end, split.maturity_months)
    rows = []
    for origin in origins:
        start = pd.Timestamp(origin)
        end = start + pd.DateOffset(months=window_months)
        window = frame[(dates >= start) & (dates < end) & (dates <= maturity_cutoff)]
        development = frame[dates <= months_before(start, split.label_embargo_months + 1)]
        if window[d.target].nunique() < 2 or development[d.target].nunique() < 2 \
                or development[d.date_column].nunique() < 2:
            LOGGER.warning("Backtest origin %s skipped: insufficient data.", origin)
            continue
        validation_start = row_boundary(development[d.date_column],
                                         1 - split.validation_fraction)
        train = development[development[d.date_column] < validation_start]
        validation = development[development[d.date_column] >= validation_start]
        if train[d.target].nunique() < 2 or validation[d.target].nunique() < 2:
            LOGGER.warning("Backtest origin %s skipped: single-class partition.", origin)
            continue
        cols = f.model_features
        estimator = build_estimator(spec, f, m.random_state)
        estimator.fit(train[cols], train[d.target].to_numpy(int))
        calibrator = ProbabilityCalibrator(m.calibration).fit(
            estimator.predict_proba(validation[cols])[:, 1], validation[d.target].to_numpy(int))
        if m.refit_on_development:
            estimator = clone(estimator).fit(development[cols],
                                             development[d.target].to_numpy(int))
        pd_ = calibrator.transform(estimator.predict_proba(window[cols])[:, 1])
        metrics = probability_metrics(window[d.target], pd_)
        rows.append({"origin": f"{start:%Y-%m}", "evaluation_window":
                     f"{start:%Y-%m} to {(end - pd.DateOffset(months=1)):%Y-%m}",
                     "development_window": f"{development[d.date_column].min():%Y-%m} to "
                                           f"{development[d.date_column].max():%Y-%m}",
                     "development_rows": len(development), "evaluation_rows": len(window),
                     "roc_auc": metrics["roc_auc"], "brier_score": metrics["brier_score"],
                     "expected_calibration_error": metrics["expected_calibration_error"],
                     "mean_predicted_pd": metrics["mean_predicted_pd"],
                     "observed_default_rate": metrics["observed_default_rate"],
                     "calibration_in_the_large": metrics["observed_default_rate"]
                     - metrics["mean_predicted_pd"]})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["roc_auc_range_across_origins"] = float(np.ptp(table["roc_auc"]))
    return table
