import copy

import pytest
import yaml
from helpers import DEFAULT_CONFIG

from credit_decisions.config import (
    ConfigError,
    Settings,
    _read_yaml,
    apply_overrides,
    parse_override,
)


@pytest.fixture
def raw():
    return _read_yaml(DEFAULT_CONFIG)


def test_default_config_loads_with_typed_sections():
    s = Settings.load(DEFAULT_CONFIG)
    assert s.data.expected_sha256
    assert len(s.data.expected_sha256) == 64
    assert s.split.maturity_months == 36
    assert s.split.label_embargo_months == 36
    assert s.features.use_geographic is False
    assert "zip_code" not in s.features.model_features
    assert "experience_c" not in s.features.model_features
    assert s.decision.review_capacity_fraction == pytest.approx(0.10)
    assert s.models.candidates["logistic_regression"]["C"] == (0.01, 0.1, 1.0)
    assert len(s.fingerprint) == 64


def test_fingerprint_changes_with_any_setting():
    a = Settings.load(DEFAULT_CONFIG)
    b = Settings.load(DEFAULT_CONFIG, {"decision.margin_if_repaid_rate": 0.11})
    assert a.fingerprint != b.fingerprint


def test_extends_merges_child_over_base(tmp_path):
    (tmp_path / "base.yaml").write_text(DEFAULT_CONFIG.read_text(encoding="utf-8"),
                                        encoding="utf-8")
    (tmp_path / "child.yaml").write_text(
        'extends: "base.yaml"\nsplit:\n  label_embargo_months: 0\n', encoding="utf-8")
    s = Settings.load(tmp_path / "child.yaml")
    assert s.split.label_embargo_months == 0
    assert s.split.maturity_months == 36


def test_circular_extends_rejected(tmp_path):
    (tmp_path / "a.yaml").write_text('extends: "b.yaml"\n', encoding="utf-8")
    (tmp_path / "b.yaml").write_text('extends: "a.yaml"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="Circular"):
        Settings.load(tmp_path / "a.yaml")


def test_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        Settings.load(tmp_path / "absent.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("data: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid YAML"):
        Settings.load(bad)
    bad.write_text("- a list", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        Settings.load(bad)


def test_unknown_key_rejected(raw):
    raw["decision"]["benefit_if_repaid_usd"] = 500
    with pytest.raises(ConfigError, match="Unknown key"):
        Settings.from_dict(raw)


def test_missing_section_rejected(raw):
    del raw["governance"]
    with pytest.raises(ConfigError, match="Missing key"):
        Settings.from_dict(raw)


@pytest.mark.parametrize(("path", "value", "message"), [
    ("split.test_fraction", 0.6, "out of range"),
    ("split.validation_fraction", 0, "out of range"),
    ("split.observation_end", "2018/12", "YYYY-MM"),
    ("split.maturity_months", -1, "integer"),
    ("data.expected_sha256", "abc", "hex digest"),
    ("models.selection_metric", "accuracy", "selection_metric"),
    ("models.calibration", "beta", "calibration"),
    ("models.candidates", {"svm": {"C": [1]}}, "Unsupported model family"),
    ("models.candidates", {"logistic_regression": {"C": 1}}, "non-empty list"),
    ("decision.loss_given_default", 1.5, "out of range"),
    ("decision.review_capacity_fraction", 1.0, "out of range"),
    ("decision.exposure_column", "revenue_missing", "exposure_column"),
    ("decision.income_before_default_rate", 0.9, "must exceed"),
    ("decision.sensitivity", {"discount_rate": [0.1]}, "not a sensitivity parameter"),
    ("evaluation.period_frequency", "W", "M, Q or Y"),
    ("evaluation.backtest_origins", ["2015-13"], "YYYY-MM"),
    ("features.use_geographic", "yes", "true or false"),
    ("features.high_cardinality", ["fico_n"], "subset of categorical"),
    ("features.log_transform", ["purpose"], "subset of numeric"),
    ("features.winsor_quantiles", [0.9, 0.1], "lower must be below upper"),
    ("quality.valid_ranges", {"fico_n": [900, 300]}, "low > high"),
])
def test_invalid_values_rejected(raw, path, value, message):
    with pytest.raises(ConfigError, match=message):
        Settings.from_dict(apply_overrides(raw, {path: value}))


@pytest.mark.parametrize("column", ["int_rate", "grade", "Default", "issue_d", "id", "desc"])
def test_forbidden_columns_cannot_be_features(raw, column):
    raw = copy.deepcopy(raw)
    raw["features"]["numeric"].append(column)
    with pytest.raises(ConfigError, match="forbidden"):
        Settings.from_dict(raw)


def test_feature_overlap_and_empty_features_rejected(raw):
    overlap = apply_overrides(raw, {"features.categorical": ["fico_n"]})
    with pytest.raises(ConfigError, match="both numeric and categorical"):
        Settings.from_dict(overlap)
    only_geo = apply_overrides(raw, {"features.numeric": [], "features.categorical":
                                     ["addr_state", "zip_code"], "features.log_transform": [],
                                     "features.high_cardinality": []})
    with pytest.raises(ConfigError):
        Settings.from_dict(only_geo)


def test_overrides_and_parse_override(raw):
    assert parse_override("split.label_embargo_months=0") == ("split.label_embargo_months", 0)
    assert parse_override("evaluation.backtest_origins=[2015-10]")[1] == ["2015-10"]
    with pytest.raises(ConfigError, match="key.path=value"):
        parse_override("novalue")
    with pytest.raises(ConfigError, match="does not exist"):
        apply_overrides(raw, {"split.nonexistent": 1})
    with pytest.raises(ConfigError, match="does not exist"):
        apply_overrides(raw, {"nosection.key": 1})


def test_geography_switch_changes_model_features():
    s = Settings.load(DEFAULT_CONFIG, {"features.use_geographic": True})
    assert {"addr_state", "zip_code"} <= set(s.features.model_features)
    assert not set(s.features.without_geography().model_features) & {"addr_state", "zip_code"}


def test_yaml_roundtrip_of_raw_is_stable():
    s = Settings.load(DEFAULT_CONFIG)
    again = Settings.from_dict(yaml.safe_load(yaml.safe_dump(s.raw)))
    assert again.fingerprint == s.fingerprint
