import json

import pandas as pd
import pytest
from helpers import DEFAULT_CONFIG, fast_settings

from credit_decisions.pipeline import run_pipeline

EXPECTED_OUTPUTS = [
    "run_summary.json", "report.md", "data_quality_report.json", "vintage_profile.csv",
    "partition_summary.csv", "validation_model_comparison.csv",
    "validation_threshold_sweep.csv", "test_metrics.csv", "test_metric_confidence_intervals.csv",
    "test_calibration.csv", "performance_by_period.csv", "rolling_origin_backtest.csv",
    "test_policy_comparison.csv", "test_policy_bootstrap.csv", "test_sensitivity_analysis.csv",
    "geographic_ablation.csv", "test_decisions_by_addr_state.csv",
    "test_permutation_importance.csv", "test_primary_reason_frequency.csv",
]


def test_complete_pipeline_writes_audit_artifacts(trained_run):
    reports = trained_run["reports"]
    for name in EXPECTED_OUTPUTS:
        assert (reports / name).exists(), name
    # Threshold analysis happens on validation only; no test-set sweep is produced.
    assert not (reports / "test_threshold_sweep.csv").exists()
    summary = json.loads((reports / "run_summary.json").read_text(encoding="utf-8"))
    checks = summary["leakage_checks"]
    assert checks["no_id_overlap"]
    assert checks["embargo_respected"]
    # Without a loan-term field the guarantee is limited to terms up to the embargo length.
    assert checks["loan_term_field_available"] is False
    assert checks["development_labels_observable_at_test_start_for_terms_up_to_months"] == 36
    assert checks["whole_months_excluded_between_development_and_test"] >= 36
    assert checks["test_used_for_selection_or_thresholds"] is False
    assert summary["data"]["excluded_immature_rows"] > 0
    assert summary["evidence_type"].startswith("offline")
    assert summary["model_artifact"]["sha256"]
    assert set(summary["decision_policy"]["test_decision_counts"]) == {"approve", "review",
                                                                      "decline"}
    partitions = pd.read_csv(reports / "partition_summary.csv")
    assert partitions["last_month"].max() <= "2015-12"
    comparison = pd.read_csv(reports / "validation_model_comparison.csv")
    assert comparison["selected"].sum() == 1
    assert len(comparison) == 4
    assert "Credit decision run report" in (reports / "report.md").read_text(encoding="utf-8")


def test_run_summary_is_strict_json(trained_run):
    text = (trained_run["reports"] / "run_summary.json").read_text(encoding="utf-8")
    json.loads(text, parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


def test_pipeline_is_deterministic(synthetic_csv, tmp_path):
    settings = fast_settings(**{"models.candidates": {"random_forest": {
        "n_estimators": [10], "max_depth": [4]}}, "evaluation.backtest_origins": []})
    first = run_pipeline(DEFAULT_CONFIG, synthetic_csv, tmp_path / "a", settings=settings)
    second = run_pipeline(DEFAULT_CONFIG, synthetic_csv, tmp_path / "b", settings=settings)
    # Reproducible to floating-point tolerance (parallel tree building may reorder sums).
    assert first["test_metrics"] == pytest.approx(second["test_metrics"], rel=1e-9)
    a, b = (pd.DataFrame(r["test_policy_comparison"]) for r in (first, second))
    pd.testing.assert_frame_equal(a, b, rtol=1e-9)
    assert first["config_fingerprint_sha256"] == second["config_fingerprint_sha256"]


def test_pipeline_rejects_wrong_data_digest(synthetic_csv, tmp_path):
    from credit_decisions.data import DataIntegrityError

    settings = fast_settings(**{"data.expected_sha256": "0" * 64})
    with pytest.raises(DataIntegrityError):
        run_pipeline(DEFAULT_CONFIG, synthetic_csv, tmp_path, settings=settings)
