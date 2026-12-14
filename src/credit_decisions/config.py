"""Typed, strictly validated run configuration.

A configuration file is YAML. It may name a base file with ``extends:`` (resolved relative to
the file itself); the child is deep-merged over the base. Unknown keys are rejected so that a
misspelt or obsolete setting can never be silently ignored.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

SELECTION_METRICS = {
    # name: True when larger is better
    "brier_recalibrated": False,
    "log_loss_recalibrated": False,
    "roc_auc": True,
    "average_precision": True,
}
CALIBRATION_METHODS = ("sigmoid", "isotonic", "none")
MODEL_FAMILIES = ("logistic_regression", "hist_gradient_boosting", "random_forest")
# Columns that must never be predictors: incumbent underwriting outputs and outcome-time fields.
ALWAYS_FORBIDDEN = frozenset({"int_rate", "grade", "sub_grade", "loan_status"})


class ConfigError(ValueError):
    """Raised when the configuration is missing, malformed or inconsistent."""


def _section(name: str, value: Any, required: set[str], optional: set[str] = frozenset()) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"Section '{name}' must be a mapping.")
    unknown = set(value) - required - set(optional)
    if unknown:
        raise ConfigError(f"Unknown key(s) in '{name}': {sorted(unknown)}")
    missing = required - set(value)
    if missing:
        raise ConfigError(f"Missing key(s) in '{name}': {sorted(missing)}")
    return value


def _str_list(name: str, value: Any, allow_empty: bool = True) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"'{name}' must be a list of strings.")
    if not allow_empty and not value:
        raise ConfigError(f"'{name}' must not be empty.")
    if len(set(value)) != len(value):
        raise ConfigError(f"'{name}' contains duplicates.")
    return tuple(value)


def _number(name: str, value: Any, low: float | None = None, high: float | None = None,
            low_inclusive: bool = True, high_inclusive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"'{name}' must be a number.")
    if low is not None and (value < low or (value == low and not low_inclusive)):
        raise ConfigError(f"'{name}' is out of range: {value}")
    if high is not None and (value > high or (value == high and not high_inclusive)):
        raise ConfigError(f"'{name}' is out of range: {value}")
    return float(value)


def _integer(name: str, value: Any, low: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ConfigError(f"'{name}' must be an integer >= {low}.")
    return int(value)


@dataclass(frozen=True)
class DataConfig:
    source_url: str
    filename: str
    raw_dir: str
    expected_sha256: str | None
    target: str
    date_column: str
    date_format: str
    id_column: str
    minimum_rows: int

    @property
    def default_path(self) -> Path:
        return Path(self.raw_dir) / self.filename


@dataclass(frozen=True)
class QualityConfig:
    max_invalid_fraction: float
    near_constant_threshold: float
    valid_ranges: dict[str, tuple[float, float]]
    sentinels: dict[str, tuple[float, ...]]
    allowed_categories: dict[str, tuple[str, ...]]
    patterns: dict[str, str]


@dataclass(frozen=True)
class SplitConfig:
    observation_end: pd.Timestamp
    maturity_months: int
    label_embargo_months: int
    test_fraction: float
    validation_fraction: float
    validation_gap_months: int
    min_partition_rows: int


@dataclass(frozen=True)
class FeatureConfig:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    high_cardinality: tuple[str, ...]
    log_transform: tuple[str, ...]
    winsor_quantiles: tuple[float, float]
    min_category_frequency: int
    geographic: tuple[str, ...]
    use_geographic: bool
    forbidden: tuple[str, ...]

    @property
    def model_numeric(self) -> tuple[str, ...]:
        return tuple(c for c in self.numeric if self.use_geographic or c not in self.geographic)

    @property
    def model_categorical(self) -> tuple[str, ...]:
        return tuple(c for c in self.categorical
                     if self.use_geographic or c not in self.geographic)

    @property
    def model_features(self) -> list[str]:
        return [*self.model_numeric, *self.model_categorical]

    def without_geography(self) -> FeatureConfig:
        values = dict(self.__dict__)
        values["use_geographic"] = False
        return FeatureConfig(**values)


@dataclass(frozen=True)
class ModelConfig:
    random_state: int
    selection_metric: str
    calibration: str
    refit_on_development: bool
    candidates: dict[str, dict[str, tuple[Any, ...]]]


@dataclass(frozen=True)
class DecisionConfig:
    exposure_column: str
    baseline_score_column: str
    margin_if_repaid_rate: float
    exposure_at_default_fraction: float
    loss_given_default: float
    income_before_default_rate: float
    operating_cost_per_loan_usd: float
    review_cost_per_application_usd: float
    review_capacity_fraction: float
    sensitivity: dict[str, tuple[float, ...]]


@dataclass(frozen=True)
class EvaluationConfig:
    random_state: int
    bootstrap_resamples: int
    confidence_level: float
    period_frequency: str
    calibration_bins: int
    permutation_repeats: int
    permutation_sample_size: int
    backtest_origins: tuple[str, ...]
    backtest_window_months: int


@dataclass(frozen=True)
class GovernanceConfig:
    segment_column: str
    min_segment_size: int
    disparity_ratio_floor: float
    reason_codes_top_k: int
    reason_text: dict[str, str]


def _deep_merge(base: dict, override: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path, seen: tuple[Path, ...] = ()) -> dict:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular 'extends' chain at {path}")
    if not path.is_file():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Configuration file is not valid YAML: {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a mapping.")
    base_name = raw.pop("extends", None)
    if base_name is None:
        return raw
    if not isinstance(base_name, str):
        raise ConfigError("'extends' must be a file path.")
    return _deep_merge(_read_yaml(path.parent / base_name, (*seen, path)), raw)


def apply_overrides(raw: dict, overrides: dict[str, Any] | None) -> dict:
    """Apply dotted-key overrides such as ``{"split.label_embargo_months": 0}``."""
    result = copy.deepcopy(raw)
    for dotted, value in (overrides or {}).items():
        parts = dotted.split(".")
        node = result
        for part in parts[:-1]:
            if not isinstance(node.get(part), dict):
                raise ConfigError(f"Override path does not exist: {dotted}")
            node = node[part]
        if parts[-1] not in node:
            raise ConfigError(f"Override path does not exist: {dotted}")
        node[parts[-1]] = value
    return result


def parse_override(text: str) -> tuple[str, Any]:
    """Parse ``key.path=value`` where value is YAML (so numbers, lists and booleans work)."""
    if "=" not in text:
        raise ConfigError(f"Override must look like key.path=value: {text!r}")
    key, value = text.split("=", 1)
    return key.strip(), yaml.safe_load(value)


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]
    data: DataConfig
    quality: QualityConfig
    split: SplitConfig
    features: FeatureConfig
    models: ModelConfig
    decision: DecisionConfig
    evaluation: EvaluationConfig
    governance: GovernanceConfig

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> Settings:
        return cls.from_dict(apply_overrides(_read_yaml(Path(path)), overrides))

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the fully resolved configuration (stable key order)."""
        canonical = json.dumps(self.raw, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Settings:
        if not isinstance(raw, dict):
            raise ConfigError("Configuration root must be a mapping.")
        sections = {"data", "quality", "split", "features", "models", "decision", "evaluation",
                    "governance"}
        _section("root", raw, sections)
        data = _parse_data(raw["data"])
        quality = _parse_quality(raw["quality"])
        split = _parse_split(raw["split"])
        features = _parse_features(raw["features"], data)
        models = _parse_models(raw["models"])
        decision = _parse_decision(raw["decision"], features)
        evaluation = _parse_evaluation(raw["evaluation"])
        governance = _parse_governance(raw["governance"])
        return cls(copy.deepcopy(raw), data, quality, split, features, models, decision,
                   evaluation, governance)


def _parse_data(d: Any) -> DataConfig:
    keys = {"source_url", "filename", "raw_dir", "expected_sha256", "target", "date_column",
            "date_format", "id_column", "minimum_rows"}
    _section("data", d, keys)
    for key in keys - {"expected_sha256", "minimum_rows"}:
        if not isinstance(d[key], str) or not d[key]:
            raise ConfigError(f"'data.{key}' must be a non-empty string.")
    sha = d["expected_sha256"]
    if sha is not None and (not isinstance(sha, str) or len(sha) != 64
                            or any(c not in "0123456789abcdef" for c in sha.lower())):
        raise ConfigError("'data.expected_sha256' must be a 64-character hex digest or null.")
    return DataConfig(d["source_url"], d["filename"], d["raw_dir"], sha.lower() if sha else None,
                      d["target"], d["date_column"], d["date_format"], d["id_column"],
                      _integer("data.minimum_rows", d["minimum_rows"], 1))


def _parse_quality(q: Any) -> QualityConfig:
    _section("quality", q, {"max_invalid_fraction", "near_constant_threshold", "valid_ranges",
                            "sentinels", "allowed_categories", "patterns"})
    ranges = {}
    for col, bounds in (q["valid_ranges"] or {}).items():
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ConfigError(f"'quality.valid_ranges.{col}' must be [low, high].")
        low, high = (_number(f"quality.valid_ranges.{col}", b) for b in bounds)
        if low > high:
            raise ConfigError(f"'quality.valid_ranges.{col}' has low > high.")
        ranges[col] = (low, high)
    sentinels = {}
    for col, values in (q["sentinels"] or {}).items():
        if not isinstance(values, list):
            raise ConfigError(f"'quality.sentinels.{col}' must be a list.")
        sentinels[col] = tuple(_number(f"quality.sentinels.{col}", v) for v in values)
    allowed = {col: _str_list(f"quality.allowed_categories.{col}", values, allow_empty=False)
               for col, values in (q["allowed_categories"] or {}).items()}
    patterns = {}
    for col, pattern in (q["patterns"] or {}).items():
        if not isinstance(pattern, str):
            raise ConfigError(f"'quality.patterns.{col}' must be a regular expression string.")
        patterns[col] = pattern
    return QualityConfig(
        _number("quality.max_invalid_fraction", q["max_invalid_fraction"], 0, 1),
        _number("quality.near_constant_threshold", q["near_constant_threshold"], 0.5, 1,
                high_inclusive=False),
        ranges, sentinels, allowed, patterns)


def _parse_split(s: Any) -> SplitConfig:
    _section("split", s, {"observation_end", "maturity_months", "label_embargo_months",
                          "test_fraction", "validation_fraction", "validation_gap_months",
                          "min_partition_rows"})
    try:
        end = pd.Timestamp(pd.to_datetime(str(s["observation_end"]), format="%Y-%m"))
    except (ValueError, TypeError) as exc:
        raise ConfigError("'split.observation_end' must be a YYYY-MM month.") from exc
    return SplitConfig(
        end,
        _integer("split.maturity_months", s["maturity_months"]),
        _integer("split.label_embargo_months", s["label_embargo_months"]),
        _number("split.test_fraction", s["test_fraction"], 0, 0.5, False, False),
        _number("split.validation_fraction", s["validation_fraction"], 0, 0.5, False, False),
        _integer("split.validation_gap_months", s["validation_gap_months"]),
        _integer("split.min_partition_rows", s["min_partition_rows"], 1))


def _parse_features(f: Any, data: DataConfig) -> FeatureConfig:
    _section("features", f, {"numeric", "categorical", "high_cardinality", "log_transform",
                             "winsor_quantiles", "min_category_frequency", "geographic",
                             "use_geographic", "forbidden"})
    numeric = _str_list("features.numeric", f["numeric"])
    categorical = _str_list("features.categorical", f["categorical"])
    if not numeric and not categorical:
        raise ConfigError("At least one feature must be configured.")
    if set(numeric) & set(categorical):
        raise ConfigError("A feature cannot be both numeric and categorical.")
    high = _str_list("features.high_cardinality", f["high_cardinality"])
    if not set(high) <= set(categorical):
        raise ConfigError("'features.high_cardinality' must be a subset of categorical features.")
    log_cols = _str_list("features.log_transform", f["log_transform"])
    if not set(log_cols) <= set(numeric):
        raise ConfigError("'features.log_transform' must be a subset of numeric features.")
    geographic = _str_list("features.geographic", f["geographic"])
    if not set(geographic) <= set(numeric) | set(categorical):
        raise ConfigError("'features.geographic' must list configured features.")
    if not isinstance(f["use_geographic"], bool):
        raise ConfigError("'features.use_geographic' must be true or false.")
    quantiles = f["winsor_quantiles"]
    if not isinstance(quantiles, list) or len(quantiles) != 2:
        raise ConfigError("'features.winsor_quantiles' must be [lower, upper].")
    low, high_q = (_number("features.winsor_quantiles", q, 0, 1) for q in quantiles)
    if low >= high_q:
        raise ConfigError("'features.winsor_quantiles' lower must be below upper.")
    forbidden = set(_str_list("features.forbidden", f["forbidden"])) | ALWAYS_FORBIDDEN
    forbidden |= {data.target, data.date_column, data.id_column}
    clash = forbidden & (set(numeric) | set(categorical))
    if clash:
        raise ConfigError("Target, identifiers, dates, incumbent underwriting outputs or other "
                          f"forbidden columns cannot be features: {sorted(clash)}")
    config = FeatureConfig(numeric, categorical, high, log_cols, (low, high_q),
                           _integer("features.min_category_frequency",
                                    f["min_category_frequency"], 1),
                           geographic, f["use_geographic"], tuple(sorted(forbidden)))
    if not config.model_features:
        raise ConfigError("No model features remain after excluding geographic features.")
    return config


def _parse_models(m: Any) -> ModelConfig:
    _section("models", m, {"random_state", "selection_metric", "calibration",
                           "refit_on_development", "candidates"})
    if m["selection_metric"] not in SELECTION_METRICS:
        raise ConfigError(f"'models.selection_metric' must be one of {sorted(SELECTION_METRICS)}")
    if m["calibration"] not in CALIBRATION_METHODS:
        raise ConfigError(f"'models.calibration' must be one of {CALIBRATION_METHODS}")
    if not isinstance(m["refit_on_development"], bool):
        raise ConfigError("'models.refit_on_development' must be true or false.")
    candidates = m["candidates"]
    if not isinstance(candidates, dict) or not candidates:
        raise ConfigError("'models.candidates' must name at least one model family.")
    grids: dict[str, dict[str, tuple[Any, ...]]] = {}
    for name, grid in candidates.items():
        if name not in MODEL_FAMILIES:
            raise ConfigError(f"Unsupported model family '{name}'; choose from {MODEL_FAMILIES}")
        if not isinstance(grid, dict):
            raise ConfigError(f"'models.candidates.{name}' must map parameters to value lists.")
        grids[name] = {}
        for param, values in grid.items():
            if not isinstance(values, list) or not values:
                raise ConfigError(f"'models.candidates.{name}.{param}' must be a non-empty list.")
            grids[name][param] = tuple(values)
    return ModelConfig(_integer("models.random_state", m["random_state"]), m["selection_metric"],
                       m["calibration"], m["refit_on_development"], grids)


def _parse_decision(d: Any, features: FeatureConfig) -> DecisionConfig:
    _section("decision", d, {"exposure_column", "baseline_score_column",
                             "margin_if_repaid_rate", "exposure_at_default_fraction",
                             "loss_given_default", "income_before_default_rate",
                             "operating_cost_per_loan_usd", "review_cost_per_application_usd",
                             "review_capacity_fraction", "sensitivity"})
    if d["exposure_column"] not in features.numeric:
        raise ConfigError("'decision.exposure_column' must be a configured numeric feature.")
    if d["baseline_score_column"] not in features.numeric:
        raise ConfigError("'decision.baseline_score_column' must be a configured numeric feature.")
    allowed = {"margin_if_repaid_rate", "loss_given_default", "exposure_at_default_fraction",
               "income_before_default_rate"}
    sensitivity = {}
    for key, values in (d["sensitivity"] or {}).items():
        if key not in allowed:
            raise ConfigError(f"'decision.sensitivity.{key}' is not a sensitivity parameter.")
        if not isinstance(values, list) or not values:
            raise ConfigError(f"'decision.sensitivity.{key}' must be a non-empty list.")
        sensitivity[key] = tuple(_number(f"decision.sensitivity.{key}", v, 0, 1, False)
                                 for v in values)
    net_loss = (d["loss_given_default"] * d["exposure_at_default_fraction"]
                - d["income_before_default_rate"]) if all(
        isinstance(d[k], int | float) for k in ("loss_given_default",
                                                 "exposure_at_default_fraction",
                                                 "income_before_default_rate")) else 1
    if net_loss <= 0:
        raise ConfigError("loss_given_default * exposure_at_default_fraction must exceed "
                          "income_before_default_rate.")
    return DecisionConfig(
        d["exposure_column"], d["baseline_score_column"],
        _number("decision.margin_if_repaid_rate", d["margin_if_repaid_rate"], 0, 1, False),
        _number("decision.exposure_at_default_fraction", d["exposure_at_default_fraction"],
                0, 1, False),
        _number("decision.loss_given_default", d["loss_given_default"], 0, 1, False),
        _number("decision.income_before_default_rate", d["income_before_default_rate"], 0, 1),
        _number("decision.operating_cost_per_loan_usd", d["operating_cost_per_loan_usd"], 0),
        _number("decision.review_cost_per_application_usd",
                d["review_cost_per_application_usd"], 0),
        _number("decision.review_capacity_fraction", d["review_capacity_fraction"], 0, 1,
                high_inclusive=False),
        sensitivity)


def _parse_evaluation(e: Any) -> EvaluationConfig:
    _section("evaluation", e, {"random_state", "bootstrap_resamples", "confidence_level",
                               "period_frequency", "calibration_bins", "permutation_repeats",
                               "permutation_sample_size", "backtest_origins",
                               "backtest_window_months"})
    origins = _str_list("evaluation.backtest_origins", e["backtest_origins"])
    for origin in origins:
        try:
            pd.to_datetime(origin, format="%Y-%m")
        except ValueError as exc:
            raise ConfigError(f"Backtest origin must be YYYY-MM: {origin!r}") from exc
    if e["period_frequency"] not in ("M", "Q", "Y"):
        raise ConfigError("'evaluation.period_frequency' must be M, Q or Y.")
    return EvaluationConfig(
        _integer("evaluation.random_state", e["random_state"]),
        _integer("evaluation.bootstrap_resamples", e["bootstrap_resamples"]),
        _number("evaluation.confidence_level", e["confidence_level"], 0, 1, False, False),
        e["period_frequency"],
        _integer("evaluation.calibration_bins", e["calibration_bins"], 2),
        _integer("evaluation.permutation_repeats", e["permutation_repeats"], 1),
        _integer("evaluation.permutation_sample_size", e["permutation_sample_size"], 100),
        origins, _integer("evaluation.backtest_window_months", e["backtest_window_months"], 1))


def _parse_governance(g: Any) -> GovernanceConfig:
    _section("governance", g, {"segment_column", "min_segment_size", "disparity_ratio_floor",
                               "reason_codes_top_k", "reason_text"})
    text = g["reason_text"]
    if not isinstance(text, dict) or not all(isinstance(v, str) for v in text.values()):
        raise ConfigError("'governance.reason_text' must map feature names to text.")
    if not isinstance(g["segment_column"], str):
        raise ConfigError("'governance.segment_column' must be a column name.")
    return GovernanceConfig(
        g["segment_column"],
        _integer("governance.min_segment_size", g["min_segment_size"], 1),
        _number("governance.disparity_ratio_floor", g["disparity_ratio_floor"], 0, 1),
        _integer("governance.reason_codes_top_k", g["reason_codes_top_k"], 1),
        dict(text))
