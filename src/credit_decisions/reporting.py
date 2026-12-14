"""Human-readable Markdown run report built from the run summary."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def _table(rows: list[dict], columns: list[str], digits: int = 4) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(_fmt(row.get(c), digits) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def write_markdown_report(summary: dict[str, Any], path: str | Path) -> Path:
    s = summary
    metrics = s["test_metrics"]
    policy = s["decision_policy"]
    gov = s.get("governance", {})
    parts = [
        "# Credit decision run report\n",
        f"> {s['interpretation']}\n",
        "## Run\n",
        f"- Started (UTC): {s['run_started_utc']}; finished: {s['run_finished_utc']}",
        f"- Data SHA-256: `{s['data']['sha256']}` (verified against config: "
        f"{s['data']['sha256_verified_against_config']})",
        f"- Config fingerprint: `{s['config_fingerprint_sha256']}`",
        f"- Python {s['environment']['python']} on {s['environment']['platform']}; "
        f"scikit-learn {s['environment']['packages'].get('scikit-learn')}",
        f"- Model artifact SHA-256: `{s['model_artifact']['sha256']}`\n",
        "## Data and partitions\n",
        f"Rows loaded: {_fmt(s['data']['rows_loaded'])}; excluded as immature (right-censored): "
        f"{_fmt(s['data']['excluded_immature_rows'])}; excluded by the label embargo: "
        f"{_fmt(s['data']['excluded_embargo_rows'])}.\n",
        _table(s["partitions"], ["partition", "rows", "share_of_modelled_rows", "first_month",
                                 "last_month", "default_rate"]),
        f"Boundaries: {s['boundaries']}\n",
        f"Leakage checks: {s['leakage_checks']}\n",
        "## Model selection (validation only)\n",
        f"Selected **{s['model_selection']['selected']}** by "
        f"`{s['model_selection']['metric']}` among {s['model_selection']['candidates']} "
        f"candidates; calibration: {s['model_selection']['calibration']}; refit on "
        f"development data: {s['model_selection']['refit_on_development']}.\n",
        "## Held-out test performance\n",
        _table([{"scores": "calibrated PD", **metrics},
                {"scores": "uncalibrated score", **s["test_metrics_uncalibrated_score"]}],
               ["scores", "roc_auc", "gini", "ks_statistic", "average_precision", "log_loss",
                "brier_score", "expected_calibration_error", "calibration_slope",
                "mean_predicted_pd", "observed_default_rate"]),
        _table(s["test_metric_confidence_intervals"], ["metric", "estimate", "ci_lower",
                                                       "ci_upper", "resamples"]),
        f"Score PSI validation to test: {_fmt(s['score_psi_validation_to_test'])}\n",
        "### Rolling-origin backtest (design fixed in advance)\n",
        _table(s.get("rolling_origin_backtest", []),
               ["origin", "development_window", "development_rows", "evaluation_rows",
                "roc_auc", "brier_score", "mean_predicted_pd", "observed_default_rate"]),
        "## Decision policy (simulation)\n",
        f"Review band +/- {_fmt(policy['review_band'])} PD around each applicant's break-even "
        f"PD (median {_fmt(policy['median_break_even_pd_test'])}); review capacity "
        f"{_fmt(policy['review_capacity_fraction'])}; test decisions: "
        f"{policy['test_decision_counts']}.\n",
        _table(s["test_policy_comparison"], ["policy", "approval_rate", "review_rate",
                                             "default_rate_among_approved",
                                             "simulated_value_per_application_usd"], 3),
        _table(s["test_policy_bootstrap"], ["quantity", "estimate", "ci_lower", "ci_upper",
                                            "probability_positive"], 3),
        "## Governance\n",
        f"Geography in model: {gov.get('geography_in_model')}; protected attributes "
        f"available: {gov.get('protected_attributes_available')}.\n",
        _table(s["geographic_ablation"], ["variant", "evaluated_on", "roc_auc",
                                          "average_precision", "brier_recalibrated"]),
        f"Break-even decisions changed by adding geography (test): "
        f"{gov.get('decision_flip_with_vs_without_geography')}\n",
        f"Segment disparity: {gov.get('segment_disparity')}\n",
    ]
    path = Path(path)
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
