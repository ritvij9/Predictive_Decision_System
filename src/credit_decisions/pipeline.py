"""End-to-end training, evaluation, decision simulation, governance and persistence."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .artifacts import ModelBundle, environment_info, save_bundle, utc_now
from .backtest import rolling_origin_backtest
from .config import Settings
from .data import (
    DataValidationError,
    Partitions,
    load_dataset,
    temporal_partitions,
    verify_sha256,
    vintage_profile,
)
from .decision import (
    APPROVE,
    DECLINE,
    REVIEW,
    DecisionPolicy,
    LoanEconomics,
    best_score_cutoff,
    bootstrap_policy_differences,
    calibrate_review_band,
    compare_policies,
    sensitivity_analysis,
    threshold_sweep,
)
from .explain import (
    linear_coefficients,
    permutation_importance,
    reason_codes,
    reference_profile,
    risk_contributions,
)
from .governance import (
    decision_flip_rate,
    disparity_summary,
    geographic_ablation,
    segment_decision_report,
)
from .modeling import (
    bootstrap_metrics,
    calibration_summary,
    fit_final_model,
    performance_by_period,
    population_stability_index,
    probability_metrics,
    select_model,
    threshold_metrics,
)
from .reporting import write_markdown_report

LOGGER = logging.getLogger(__name__)
INTERPRETATION = ("Offline historical evaluation on loans that were approved by the incumbent "
                  "lender, with assumption-based economic simulation. Not a measurement of "
                  "business impact and not a causal estimate of a policy change.")


def _leakage_checks(parts: Partitions, settings: Settings) -> dict[str, Any]:
    d = settings.data
    train_ids, val_ids, test_ids = (set(p[d.id_column]) for p in
                                    (parts.train, parts.validation, parts.test))
    test_start = parts.test[d.date_column].min()
    development_end = parts.validation[d.date_column].max()
    excluded_months = ((test_start.year - development_end.year) * 12
                       + test_start.month - development_end.month - 1)
    checks = {
        "no_id_overlap": not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids),
        "train_before_validation": bool(parts.train[d.date_column].max()
                                        < parts.validation[d.date_column].min()),
        "validation_before_test": bool(development_end < test_start),
        "whole_months_excluded_between_development_and_test": int(excluded_months),
        # The source has no loan-term field, so observability can only be guaranteed for loans
        # whose term is no longer than the embargo (36 months by default). Longer-term loans in
        # the development window may have resolved after the test start.
        "loan_term_field_available": False,
        "development_labels_observable_at_test_start_for_terms_up_to_months":
            settings.split.label_embargo_months,
        "embargo_respected": excluded_months >= settings.split.label_embargo_months,
        # Declaration by construction: the test partition is passed only to evaluation code.
        "test_used_for_selection_or_thresholds": False,
    }
    failed = [k for k in ("no_id_overlap", "train_before_validation", "validation_before_test",
                          "embargo_respected") if not checks[k]]
    if failed:
        raise DataValidationError(f"Leakage checks failed: {failed}")
    return checks


def _write_csv(frame: pd.DataFrame | None, path: Path) -> None:
    if frame is not None:
        frame.to_csv(path, index=False)


def run_pipeline(config_path: str | Path, data_path: str | Path, output_dir: str | Path,
                 model_dir: str | Path | None = None, overrides: dict[str, Any] | None = None,
                 settings: Settings | None = None) -> dict[str, Any]:
    """Train, select, calibrate, evaluate, simulate decisions and persist the model bundle."""
    started = utc_now()
    settings = settings or Settings.load(config_path, overrides)
    d, f, m, dec, ev, gov = (settings.data, settings.features, settings.models,
                             settings.decision, settings.evaluation, settings.governance)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = Path(model_dir) if model_dir is not None else out / "model"

    # ------------------------------------------------------------------ data
    data_sha = verify_sha256(data_path, d.expected_sha256)
    frame, quality = load_dataset(data_path, settings)
    parts = temporal_partitions(frame, settings.split, d.date_column, d.target)
    for name, part in (("train", parts.train), ("validation", parts.validation),
                       ("test", parts.test)):
        if part[dec.exposure_column].isna().any():
            raise DataValidationError(f"Exposure column '{dec.exposure_column}' has missing "
                                      f"values in the {name} partition.")
    leakage = _leakage_checks(parts, settings)
    maturity_cutoff = pd.Timestamp(parts.boundaries["maturity_cutoff"])
    _write_csv(vintage_profile(frame, d.date_column, d.target, maturity_cutoff),
               out / "vintage_profile.csv")
    partition_table = parts.summary(d.date_column, d.target)
    _write_csv(partition_table, out / "partition_summary.csv")
    (out / "data_quality_report.json").write_text(json.dumps(quality.to_dict(), indent=2),
                                                   encoding="utf-8")
    LOGGER.info("Partitions: %s", partition_table.to_dict("records"))

    # ------------------------------------------------------------------ modelling
    selection = select_model(parts.train, parts.validation, d.target, f, m)
    _write_csv(selection.comparison, out / "validation_model_comparison.csv")
    model = fit_final_model(selection, parts.train, parts.validation, d.target, f, m)
    y_val = parts.validation[d.target].to_numpy(int)
    y_test = parts.test[d.target].to_numpy(int)
    # Out-of-sample validation PDs: train-fitted scorer + validation-fitted calibrator.
    val_pd = model.calibrator.transform(selection.validation_scores)
    test_raw = model.raw_score(parts.test)
    test_pd = model.calibrator.transform(test_raw)

    # ------------------------------------------------------------------ decision policy
    economics = LoanEconomics.from_config(dec)
    exposure_val = parts.validation[dec.exposure_column].to_numpy(float)
    exposure_test = parts.test[dec.exposure_column].to_numpy(float)
    band = calibrate_review_band(val_pd, exposure_val, economics, dec.review_capacity_fraction)
    policy = DecisionPolicy(economics, band, dec.review_capacity_fraction)
    baseline_val = parts.validation[dec.baseline_score_column].to_numpy(float)
    baseline_test = parts.test[dec.baseline_score_column].to_numpy(float)
    fico_cutoff = best_score_cutoff(np.nan_to_num(baseline_val, nan=-np.inf), y_val,
                                    exposure_val, economics)
    _write_csv(threshold_sweep(y_val, val_pd, economics.gain_if_repaid(exposure_val),
                               economics.loss_if_default(exposure_val)),
               out / "validation_threshold_sweep.csv")
    test_decisions = policy.decide(test_pd, exposure_test)

    # ------------------------------------------------------------------ evaluation (test once)
    break_even_test = economics.break_even_pd(exposure_test)
    test_metrics = {**probability_metrics(y_test, test_pd, ev.calibration_bins),
                    **{f"at_break_even_{k}": v for k, v in
                       threshold_metrics(y_test, test_pd, break_even_test).items()}}
    raw_metrics = probability_metrics(y_test, test_raw, ev.calibration_bins)
    _write_csv(pd.DataFrame([{"scores": "calibrated_pd", **test_metrics},
                             {"scores": "uncalibrated_model_score", **raw_metrics}]),
               out / "test_metrics.csv")
    metric_ci = bootstrap_metrics(y_test, test_pd, ev.bootstrap_resamples, ev.confidence_level,
                                  ev.random_state)
    _write_csv(metric_ci, out / "test_metric_confidence_intervals.csv")
    _write_csv(calibration_summary(y_test, test_pd, ev.calibration_bins),
               out / "test_calibration.csv")
    periods = pd.concat([
        performance_by_period(parts.validation, val_pd, d.target, d.date_column,
                              ev.period_frequency, "validation"),
        performance_by_period(parts.test, test_pd, d.target, d.date_column,
                              ev.period_frequency, "test")], ignore_index=True)
    _write_csv(periods, out / "performance_by_period.csv")
    psi = population_stability_index(val_pd, test_pd)
    backtest = rolling_origin_backtest(frame, settings, selection.winner,
                                       list(ev.backtest_origins), ev.backtest_window_months)
    _write_csv(backtest, out / "rolling_origin_backtest.csv")

    policies = compare_policies(y_test, test_pd, exposure_test, baseline_test, policy,
                                fico_cutoff)
    _write_csv(policies, out / "test_policy_comparison.csv")
    policy_ci = bootstrap_policy_differences(y_test, test_pd, exposure_test, baseline_test,
                                             policy, fico_cutoff, ev.bootstrap_resamples,
                                             ev.confidence_level, ev.random_state)
    _write_csv(policy_ci, out / "test_policy_bootstrap.csv")
    sensitivity = sensitivity_analysis(y_test, test_pd, exposure_test, economics, dec.sensitivity)
    _write_csv(sensitivity, out / "test_sensitivity_analysis.csv")

    # ------------------------------------------------------------------ governance
    ablation, variants = geographic_ablation(selection.winner, f, m, parts.train,
                                             parts.validation, d.target)
    _write_csv(ablation, out / "geographic_ablation.csv")
    governance: dict[str, Any] = {"protected_attributes_available": False}
    if {"with_geography", "without_geography"} <= set(variants):
        with_geo, without_geo = (
            np.where(variants[name].predict_pd(parts.test) < break_even_test, APPROVE, DECLINE)
            for name in ("with_geography", "without_geography"))
        governance["decision_flip_with_vs_without_geography"] = decision_flip_rate(
            with_geo, without_geo)
    segments = segment_decision_report(parts.test[gov.segment_column],
                                       test_decisions["decision"], y_test, test_pd,
                                       gov.min_segment_size)
    _write_csv(segments, out / f"test_decisions_by_{gov.segment_column}.csv")
    governance["segment_disparity"] = disparity_summary(segments, gov.disparity_ratio_floor)
    governance["geography_in_model"] = sorted(set(f.geographic) & set(f.model_features))

    # ------------------------------------------------------------------ explanations
    reference = reference_profile(parts.train, f.model_numeric, f.model_categorical)
    sample_n = min(ev.permutation_sample_size, len(parts.test))
    sample = parts.test.sample(n=sample_n, random_state=ev.random_state)
    importance = permutation_importance(model, sample, sample[d.target], ev.permutation_repeats,
                                        ev.random_state)
    _write_csv(importance, out / "test_permutation_importance.csv")
    _write_csv(linear_coefficients(model), out / "linear_model_coefficients.csv")
    sample_decisions = test_decisions["decision"].to_numpy()[
        parts.test.index.get_indexer(sample.index)]
    adverse = sample[sample_decisions != APPROVE]
    if len(adverse):
        reasons = reason_codes(risk_contributions(model, adverse, reference), gov.reason_text,
                               gov.reason_codes_top_k, values=adverse, reference=reference)
        frequency = (reasons["reason_1"].replace("", "No single dominant factor")
                     .value_counts(normalize=True).rename_axis("primary_reason")
                     .reset_index(name="share_of_declined_or_reviewed"))
        _write_csv(frequency, out / "test_primary_reason_frequency.csv")

    # ------------------------------------------------------------------ persistence
    counts = test_decisions["decision"].value_counts()
    summary: dict[str, Any] = {
        "run_started_utc": started, "run_finished_utc": None,
        "evidence_type": "offline historical evaluation + assumption-based simulation",
        "interpretation": INTERPRETATION,
        "config_fingerprint_sha256": settings.fingerprint, "config": settings.raw,
        "data": {"path": str(data_path), "sha256": data_sha,
                 "sha256_verified_against_config": d.expected_sha256 is not None,
                 "rows_loaded": len(frame), "excluded_immature_rows": parts.excluded_immature,
                 "excluded_embargo_rows": parts.excluded_embargo,
                 "quality": quality.to_dict()},
        "partitions": partition_table.to_dict("records"), "boundaries": parts.boundaries,
        "leakage_checks": leakage,
        "model_selection": {"metric": m.selection_metric, "candidates": len(selection.comparison),
                            "selected": selection.winner.label,
                            "refit_on_development": m.refit_on_development,
                            "calibration": m.calibration,
                            "calibration_parameters": model.calibrator.parameters},
        "test_metrics": test_metrics, "test_metrics_uncalibrated_score": raw_metrics,
        "test_metric_confidence_intervals": metric_ci.to_dict("records"),
        "score_psi_validation_to_test": psi,
        "rolling_origin_backtest": backtest.to_dict("records"),
        "decision_policy": {**policy.to_dict(), "fico_cutoff_from_validation": fico_cutoff,
                            "median_break_even_pd_test": float(np.median(break_even_test)),
                            "test_decision_counts": {k: int(counts.get(k, 0))
                                                     for k in (APPROVE, REVIEW, DECLINE)}},
        "test_policy_comparison": policies.to_dict("records"),
        "test_policy_bootstrap": policy_ci.to_dict("records"),
        "governance": governance, "geographic_ablation": ablation.to_dict("records"),
        "environment": environment_info(),
    }
    metadata = {"created_utc": utc_now(), "model": selection.winner.label,
                "config_fingerprint_sha256": settings.fingerprint, "data_sha256": data_sha,
                "training_window": [f"{parts.train[d.date_column].min():%Y-%m}",
                                    f"{parts.validation[d.date_column].max():%Y-%m}"],
                "refit_on_development": m.refit_on_development,
                "calibration": m.calibration, "environment": summary["environment"],
                "intended_use": "Research and demonstration of credit-risk decisioning. "
                                "Not validated for real lending decisions."}
    bundle = ModelBundle(model, policy, list(f.numeric), list(f.categorical),
                         dec.exposure_column, settings.quality, reference, gov.reason_text,
                         gov.reason_codes_top_k, metadata)
    model_path, meta_path = save_bundle(bundle, model_dir)
    summary["model_artifact"] = {"path": str(model_path), "metadata": str(meta_path),
                                 "sha256": bundle.metadata["model_sha256"]}
    summary["run_finished_utc"] = utc_now()
    (out / "run_summary.json").write_text(
        json.dumps(_clean_json(summary), indent=2, allow_nan=False), encoding="utf-8")
    write_markdown_report(_clean_json(summary), out / "report.md")
    LOGGER.info("Pipeline completed; selected %s", selection.winner.label)
    # Backwards-compatible keys
    summary["selected_model"] = selection.winner.label
    summary["test_rows"] = len(parts.test)
    return summary


def _clean_json(value: Any) -> Any:
    """Recursively convert to strict-JSON types (NaN/inf become null)."""
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set):
        return [_clean_json(v) for v in value]
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m")
    if value is None or isinstance(value, str):
        return value
    return str(value)
