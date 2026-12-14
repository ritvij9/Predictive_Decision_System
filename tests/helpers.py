"""Shared constants and helpers for the test suite."""

from __future__ import annotations

from pathlib import Path

from credit_decisions.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"

# Small, fast variant of the production configuration for synthetic data.
FAST_OVERRIDES = {
    "data.expected_sha256": None,
    "data.minimum_rows": 100,
    "models.candidates": {
        "logistic_regression": {"C": [0.1, 1.0]},
        "hist_gradient_boosting": {"learning_rate": [0.1], "max_iter": [40],
                                   "max_leaf_nodes": [7], "min_samples_leaf": [40]},
        "random_forest": {"n_estimators": [15], "max_depth": [5], "min_samples_leaf": [30]},
    },
    "evaluation.bootstrap_resamples": 40,
    "evaluation.permutation_sample_size": 500,
    "evaluation.permutation_repeats": 1,
    "evaluation.backtest_origins": ["2014-10", "2015-10"],
    "governance.min_segment_size": 50,
}


def fast_settings(**extra) -> Settings:
    return Settings.load(DEFAULT_CONFIG, {**FAST_OVERRIDES, **extra})
