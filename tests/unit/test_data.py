import hashlib
import io

import numpy as np
import pandas as pd
import pytest
from helpers import fast_settings

from credit_decisions import data as data_module
from credit_decisions.data import (
    DataIntegrityError,
    DataValidationError,
    chronological_split,
    clean_features,
    download_dataset,
    load_and_validate,
    load_dataset,
    months_before,
    parse_dates,
    read_source,
    row_boundary,
    sha256_file,
    temporal_partitions,
    verify_sha256,
    vintage_profile,
)
from credit_decisions.synthetic import make_loans

# ----------------------------------------------------------------------------- integrity


def test_sha256_and_verification(tmp_path):
    path = tmp_path / "f.csv"
    path.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert sha256_file(path) == digest
    assert verify_sha256(path, digest.upper()) == digest
    assert verify_sha256(path, None) == digest
    with pytest.raises(DataIntegrityError, match="mismatch"):
        verify_sha256(path, "0" * 64)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_download_verifies_digest_and_is_atomic(tmp_path, monkeypatch):
    payload = b"id,issue_d\n1,Dec-2015\n"
    monkeypatch.setattr(data_module, "urlopen", lambda *a, **k: _FakeResponse(payload))
    target = tmp_path / "raw" / "data.csv"
    download_dataset("https://example.org/x", target, hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload
    assert not target.with_suffix(".csv.part").exists()


def test_download_rejects_wrong_digest_and_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "urlopen", lambda *a, **k: _FakeResponse(b"tampered"))
    target = tmp_path / "data.csv"
    with pytest.raises(DataIntegrityError):
        download_dataset("https://example.org/x", target, "0" * 64)
    assert not target.exists()
    assert not target.with_suffix(".csv.part").exists()


def test_download_rejects_empty_file(tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "urlopen", lambda *a, **k: _FakeResponse(b""))
    with pytest.raises(DataValidationError, match="empty"):
        download_dataset("https://example.org/x", tmp_path / "d.csv")


def test_download_retries_network_errors_then_fails(tmp_path, monkeypatch):
    calls = []

    def failing(*args, **kwargs):
        calls.append(1)
        raise OSError("network down")

    monkeypatch.setattr(data_module, "urlopen", failing)
    monkeypatch.setattr(data_module.time, "sleep", lambda s: None)
    with pytest.raises(DataValidationError, match="after 3 attempts"):
        download_dataset("https://example.org/x", tmp_path / "d.csv", retries=3)
    assert len(calls) == 3


def test_existing_file_is_verified_not_overwritten(tmp_path, monkeypatch):
    target = tmp_path / "d.csv"
    target.write_bytes(b"local")
    monkeypatch.setattr(data_module, "urlopen", lambda *a, **k: pytest.fail("no download"))
    assert download_dataset("u", target, hashlib.sha256(b"local").hexdigest()) == target
    with pytest.raises(DataIntegrityError):
        download_dataset("u", target, "0" * 64)


# ----------------------------------------------------------------------------- loading


def test_read_source_selects_columns_and_reports_missing(tmp_path):
    path = tmp_path / "d.csv"
    make_loans(n=50).to_csv(path, index=False)
    frame = read_source(path, ["id", "fico_n", "purpose"], numeric=["fico_n"])
    assert list(frame.columns) == ["id", "fico_n", "purpose"]
    with pytest.raises(DataValidationError, match="Missing required columns"):
        read_source(path, ["id", "int_rate"])
    with pytest.raises(DataValidationError, match="not found"):
        read_source(tmp_path / "absent.csv", ["id"])


def test_parse_dates_uses_explicit_format():
    parsed = parse_dates(pd.Series(["Dec-2015", "Jan-2007"]), "%b-%Y")
    assert list(parsed.dt.strftime("%Y-%m")) == ["2015-12", "2007-01"]
    with pytest.raises(DataValidationError, match="do not match format"):
        parse_dates(pd.Series(["Dec-2015", "2015-12-01", None]), "%b-%Y")


def test_load_validate_and_binary_target(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"id": [str(i) for i in range(30)],
                  "issue_d": pd.date_range("2020-01-01", periods=30),
                  "Default": [0, 1] * 15}).to_csv(path, index=False)
    frame = load_and_validate(path, minimum_rows=20)
    assert frame["Default"].isin([0, 1]).all()


@pytest.mark.parametrize(("frame", "message"), [
    ({"id": ["x", "x"], "issue_d": ["2020-01-01", "2020-02-01"], "Default": [0, 1]},
     "not unique"),
    ({"id": ["x", None], "issue_d": ["2020-01-01", "2020-02-01"], "Default": [0, 1]},
     "missing values"),
    ({"id": ["x", "y"], "issue_d": ["2020-01-01", "2020-02-01"], "Default": [0, 2]},
     "binary"),
    ({"id": ["x", "y"], "issue_d": ["2020-01-01", "bad"], "Default": [0, 1]},
     "invalid or missing"),
    ({"id": ["x", "y"], "Default": [0, 1]}, "Missing required columns"),
])
def test_hard_contract_violations(tmp_path, frame, message):
    path = tmp_path / "data.csv"
    pd.DataFrame(frame).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match=message):
        load_and_validate(path, minimum_rows=1)


def test_minimum_rows_enforced(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"id": ["x"], "issue_d": ["2020-01-01"], "Default": [0]}).to_csv(path)
    with pytest.raises(DataValidationError, match="at least 5 rows"):
        load_and_validate(path, minimum_rows=5)


# ----------------------------------------------------------------------------- quality


def test_clean_features_applies_every_rule():
    s = fast_settings()
    raw = pd.DataFrame({
        "dti_n": ["10", "999", "-5", "abc"], "fico_n": [700, 900, 650, 680],
        "purpose": ["car", "crypto", " car ", ""],
        "zip_code": ["100xx", "10xx", "945xx", None],
        "addr_state": ["CA", "ca", "NY", "TX"]})
    cleaned, counts = clean_features(raw, s.quality, ["dti_n", "fico_n"],
                                     ["purpose", "zip_code", "addr_state"])
    assert cleaned["dti_n"].tolist()[0] == 10
    assert cleaned["dti_n"].isna().sum() == 3
    assert counts["dti_n"] == {"non_numeric": 1, "sentinel": 1, "out_of_range": 1}
    assert counts["fico_n"] == {"out_of_range": 1}
    assert cleaned["purpose"].tolist()[2] == "car"          # whitespace stripped
    assert counts["purpose"] == {"unknown_category": 1}
    assert counts["zip_code"] == {"pattern_mismatch": 1}
    assert counts["addr_state"] == {"pattern_mismatch": 1}
    assert cleaned["purpose"].dtype == object


def test_load_dataset_reports_quality_and_rejects_bad_data(tmp_path):
    s = fast_settings()
    loans = make_loans(n=800, seed=1)
    path = tmp_path / "loans.csv"
    loans.to_csv(path, index=False)
    frame, report = load_dataset(path, s)
    assert report.rows == 800
    assert "desc" not in frame.columns
    assert report.to_dict()["invalid_values_set_to_missing"].get("dti_n", {}).get("sentinel", 0) \
        == int((loans["dti_n"] == 999).sum())
    # Too many invalid values in one column -> strict failure, lenient warning
    loans.loc[:100, "fico_n"] = 2000
    loans.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="tolerance"):
        load_dataset(path, s)
    _, lenient = load_dataset(path, s, strict=False)
    assert lenient.warnings


def test_near_constant_feature_rejected(tmp_path):
    s = fast_settings(**{"features.numeric": ["revenue", "dti_n", "loan_amnt", "fico_n"],
                         "features.categorical": ["emp_length"],
                         "features.high_cardinality": [], "features.geographic": [],
                         "governance.segment_column": "emp_length"})
    loans = make_loans(n=500)
    loans["emp_length"] = "10+ years"
    path = tmp_path / "loans.csv"
    loans.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="near-constant"):
        load_dataset(path, s)


def test_dates_after_observation_end_rejected(tmp_path):
    s = fast_settings(**{"split.observation_end": "2017-12"})
    path = tmp_path / "loans.csv"
    make_loans(n=300).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="observation_end"):
        load_dataset(path, s)


# ----------------------------------------------------------------------------- partitions


def _monthly_frame(counts: dict[str, int], rate: float = 0.2) -> pd.DataFrame:
    rows = []
    for month, n in counts.items():
        for i in range(n):
            rows.append({"issue_d": pd.Timestamp(month), "Default": int(i < max(1, n * rate))})
    frame = pd.DataFrame(rows)
    frame["id"] = range(len(frame))
    return frame


def test_row_boundary_respects_row_share_not_month_count():
    # 10 small early months and 2 large late months: a month-count split would put the
    # boundary far too late; the row-share boundary keeps ~50% of rows on each side.
    counts = {**{f"2010-{m:02d}": 10 for m in range(1, 11)}, "2010-11": 100, "2010-12": 140}
    frame = _monthly_frame(counts)
    boundary = row_boundary(frame["issue_d"], 0.5)
    assert boundary == pd.Timestamp("2010-12-01")
    with pytest.raises(DataValidationError):
        row_boundary(frame["issue_d"].iloc[:5], 0.5)


def test_months_before_returns_month_start():
    assert months_before(pd.Timestamp("2015-10-01"), 37) == pd.Timestamp("2012-09-01")


def test_temporal_partitions_enforce_maturity_embargo_and_no_overlap():
    s = fast_settings()
    months = pd.period_range("2007-06", "2018-12", freq="M").to_timestamp()
    frame = _monthly_frame({str(m.date()): 30 for m in months})
    parts = temporal_partitions(frame, s.split, "issue_d", "Default")
    maturity_cutoff = pd.Timestamp("2015-12-01")
    assert parts.test["issue_d"].max() <= maturity_cutoff
    assert parts.excluded_immature == int((frame["issue_d"] > maturity_cutoff).sum())
    test_start = parts.test["issue_d"].min()
    dev_end = parts.validation["issue_d"].max()
    excluded = (test_start.year - dev_end.year) * 12 + test_start.month - dev_end.month - 1
    assert excluded == s.split.label_embargo_months
    assert parts.train["issue_d"].max() < parts.validation["issue_d"].min()
    ids = [set(p["id"]) for p in (parts.train, parts.validation, parts.test)]
    assert not (ids[0] & ids[1])
    assert not (ids[0] & ids[2])
    assert not (ids[1] & ids[2])
    matured_rows = int((frame["issue_d"] <= maturity_cutoff).sum())
    assert abs(len(parts.test) / matured_rows - s.split.test_fraction) < 0.02
    dev_rows = len(parts.train) + len(parts.validation)
    assert abs(len(parts.validation) / dev_rows - s.split.validation_fraction) < 0.03
    summary = parts.summary("issue_d", "Default")
    assert summary["rows"].sum() == len(parts.development) + len(parts.test)
    assert set(parts.boundaries) == {"maturity_cutoff", "development_end", "validation_start",
                                     "test_start"}


def test_zero_embargo_makes_development_adjacent_to_test():
    s = fast_settings(**{"split.label_embargo_months": 0})
    months = pd.period_range("2010-01", "2015-12", freq="M").to_timestamp()
    frame = _monthly_frame({str(m.date()): 30 for m in months})
    parts = temporal_partitions(frame, s.split, "issue_d", "Default")
    assert parts.validation["issue_d"].max() == months_before(parts.test["issue_d"].min(), 1)


def test_validation_gap_excludes_months():
    s = fast_settings(**{"split.validation_gap_months": 2, "split.label_embargo_months": 0})
    months = pd.period_range("2010-01", "2015-12", freq="M").to_timestamp()
    frame = _monthly_frame({str(m.date()): 30 for m in months})
    parts = temporal_partitions(frame, s.split, "issue_d", "Default")
    gap = parts.validation["issue_d"].min() - parts.train["issue_d"].max()
    assert gap.days > 80


def test_partition_errors():
    s = fast_settings()
    late = _monthly_frame({"2017-01": 50, "2017-02": 50})
    with pytest.raises(DataValidationError, match="maturity"):
        temporal_partitions(late, s.split, "issue_d", "Default")
    short = _monthly_frame({"2014-01": 50, "2014-02": 50, "2015-01": 50})
    with pytest.raises(DataValidationError, match="embargo leaves no development"):
        temporal_partitions(short, s.split, "issue_d", "Default")
    months = pd.period_range("2007-06", "2015-12", freq="M").to_timestamp()
    tiny = _monthly_frame({str(m.date()): 2 for m in months})
    with pytest.raises(DataValidationError, match="min_partition_rows"):
        temporal_partitions(tiny, s.split, "issue_d", "Default")
    single = _monthly_frame({str(m.date()): 30 for m in months}, rate=0.0)
    single["Default"] = 0
    with pytest.raises(DataValidationError, match="single target class"):
        temporal_partitions(single, fast_settings(**{"split.min_partition_rows": 1}).split,
                            "issue_d", "Default")


def test_vintage_profile_flags_matured_months():
    frame = _monthly_frame({"2015-11": 10, "2015-12": 10, "2016-01": 10})
    profile = vintage_profile(frame, "issue_d", "Default", pd.Timestamp("2015-12-01"))
    assert profile["matured"].tolist() == [True, True, False]
    assert np.allclose(profile["default_rate"], 0.2)


# ----------------------------------------------------------------------------- legacy split


def test_temporal_partitions_do_not_overlap(sample_frame):
    train, val, test = chronological_split(sample_frame)
    assert train.issue_d.max() < val.issue_d.min()
    assert val.issue_d.max() < test.issue_d.min()
    assert len(train) + len(val) + len(test) == len(sample_frame)


def test_chronological_split_works_with_three_dates():
    frame = pd.DataFrame({"issue_d": pd.to_datetime(["2020-01-01", "2020-02-01",
                                                     "2020-03-01"] * 10)})
    train, val, test = chronological_split(frame)
    assert len(train)
    assert len(val)
    assert len(test)
    with pytest.raises(DataValidationError):
        chronological_split(frame.iloc[:2])
    with pytest.raises(ValueError, match="fractions"):
        chronological_split(frame, validation_fraction=0.3, test_fraction=0.3)
