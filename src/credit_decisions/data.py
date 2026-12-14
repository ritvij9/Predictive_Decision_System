"""Dataset acquisition, integrity checks, quality validation and temporal partitioning."""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from . import __version__
from .config import QualityConfig, Settings, SplitConfig

LOGGER = logging.getLogger(__name__)


class DataValidationError(ValueError):
    """Raised when source data violates the expected contract."""


class DataIntegrityError(DataValidationError):
    """Raised when a file's SHA-256 digest does not match the expected value."""


# --------------------------------------------------------------------------- acquisition


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected: str | None) -> str:
    """Return the file digest; raise :class:`DataIntegrityError` if it differs from expected."""
    actual = sha256_file(path)
    if expected is not None and actual != expected.lower():
        raise DataIntegrityError(
            f"SHA-256 mismatch for {path}: expected {expected}, found {actual}. The file is "
            "corrupt, incomplete or a different dataset version.")
    return actual


def download_dataset(url: str, destination: str | Path, expected_sha256: str | None = None,
                     *, overwrite: bool = False, retries: int = 3, timeout: float = 60.0,
                     chunk_size: int = 1024 * 1024) -> Path:
    """Download atomically to ``destination`` and verify the digest when one is expected.

    An existing file is never replaced unless ``overwrite`` is true; it is verified instead.
    """
    target = Path(destination)
    if target.exists() and not overwrite:
        verify_sha256(target, expected_sha256)
        LOGGER.info("Using existing dataset %s", target)
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    request = Request(url, headers={"User-Agent": f"predictive-decision-system/{__version__}"})
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            digest = hashlib.sha256()
            with urlopen(request, timeout=timeout) as response, temporary.open("wb") as output:
                while chunk := response.read(chunk_size):
                    output.write(chunk)
                    digest.update(chunk)
            if temporary.stat().st_size == 0:
                raise DataValidationError("Downloaded dataset is empty.")
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256.lower():
                raise DataIntegrityError(
                    f"Downloaded file digest {digest.hexdigest()} does not match the expected "
                    f"{expected_sha256}.")
            temporary.replace(target)
            LOGGER.info("Downloaded dataset to %s (%d bytes)", target, target.stat().st_size)
            return target
        except DataValidationError:
            temporary.unlink(missing_ok=True)
            raise
        except OSError as exc:  # network and file-system errors are retried
            temporary.unlink(missing_ok=True)
            last_error = exc
            LOGGER.warning("Download attempt %d/%d failed: %s", attempt, retries, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
    raise DataValidationError(f"Download failed after {retries} attempts: {last_error}")


# --------------------------------------------------------------------------- loading


def read_source(path: str | Path, columns: list[str], numeric: list[str] | tuple[str, ...] = (),
                ) -> pd.DataFrame:
    """Read only the required columns, with text columns kept as strings."""
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"Data file not found: {path}")
    header = pd.read_csv(path, nrows=0).columns
    missing = sorted(set(columns) - set(header))
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    dtypes = {c: str for c in columns if c not in numeric}
    return pd.read_csv(path, usecols=columns, dtype=dtypes, keep_default_na=True,
                       na_values=[""], low_memory=False)[columns]


def parse_dates(values: pd.Series, date_format: str) -> pd.Series:
    """Parse with an explicit format; raise listing examples of any value that does not match."""
    parsed = pd.to_datetime(values, format=date_format, errors="coerce")
    bad = parsed.isna()
    if bad.any():
        examples = values[bad].astype(str).unique()[:5].tolist()
        raise DataValidationError(
            f"{int(bad.sum())} date value(s) are missing or do not match format {date_format!r}; "
            f"examples: {examples}")
    return parsed


def validate_core(frame: pd.DataFrame, target: str, date_column: str, id_column: str,
                  minimum_rows: int, date_format: str | None = None) -> pd.DataFrame:
    """Hard contract checks shared by every loader: identifiers, target and dates."""
    missing = {target, date_column, id_column} - set(frame.columns)
    if missing:
        raise DataValidationError(f"Missing required columns: {sorted(missing)}")
    if len(frame) < minimum_rows:
        raise DataValidationError(f"Expected at least {minimum_rows} rows; found {len(frame)}.")
    if frame[id_column].isna().any():
        raise DataValidationError("Loan identifiers contain missing values.")
    if frame[id_column].duplicated().any():
        raise DataValidationError("Loan identifiers are not unique.")
    frame = frame.copy()
    frame[target] = pd.to_numeric(frame[target], errors="coerce")
    if frame[target].isna().any() or not set(frame[target].unique()) <= {0, 1}:
        raise DataValidationError("Target must be complete and binary (0/1).")
    frame[target] = frame[target].astype(int)
    if date_format:
        frame[date_column] = parse_dates(frame[date_column], date_format)
    else:
        frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
        if frame[date_column].isna().any():
            raise DataValidationError("Origination dates contain invalid or missing values.")
    return frame.sort_values([date_column, id_column], kind="stable").reset_index(drop=True)


def load_and_validate(path: str | Path, target: str = "Default", date_column: str = "issue_d",
                      minimum_rows: int = 1000, id_column: str = "id",
                      date_format: str | None = None) -> pd.DataFrame:
    """Load a CSV and apply the hard contract checks (kept for backwards compatibility)."""
    return validate_core(pd.read_csv(path, low_memory=False), target, date_column, id_column,
                         minimum_rows, date_format)


# --------------------------------------------------------------------------- quality


@dataclass
class DataQualityReport:
    rows: int
    columns: list[str]
    date_range: tuple[str, str]
    target_rate: float
    invalid_counts: dict[str, dict[str, int]] = field(default_factory=dict)
    missing_fraction: dict[str, float] = field(default_factory=dict)
    near_constant: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"rows": self.rows, "columns": self.columns, "date_range": list(self.date_range),
                "target_rate": self.target_rate, "invalid_values_set_to_missing":
                self.invalid_counts, "missing_fraction_after_cleaning": self.missing_fraction,
                "near_constant_features": self.near_constant, "warnings": self.warnings}


def clean_features(frame: pd.DataFrame, quality: QualityConfig, numeric: list[str] | tuple,
                   categorical: list[str] | tuple) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Coerce types and set rule-violating values to missing; return counts per rule.

    Rules: non-numeric text, sentinel codes, out-of-range numbers, unknown categories and
    pattern mismatches. Missing values are later imputed inside the fitted model pipeline.
    """
    frame = frame.copy()
    counts: dict[str, dict[str, int]] = {}
    for col in numeric:
        if col not in frame:
            continue
        values = pd.to_numeric(frame[col], errors="coerce").astype(float)
        col_counts = {"non_numeric": int((values.isna() & frame[col].notna()).sum())}
        sentinel = values.isin(quality.sentinels.get(col, ()))
        col_counts["sentinel"] = int(sentinel.sum())
        values = values.mask(sentinel)
        if col in quality.valid_ranges:
            low, high = quality.valid_ranges[col]
            out = values.notna() & ((values < low) | (values > high))
            col_counts["out_of_range"] = int(out.sum())
            values = values.mask(out)
        frame[col] = values
        counts[col] = {k: v for k, v in col_counts.items() if v}
    for col in categorical:
        if col not in frame:
            continue
        values = frame[col].astype(object).where(frame[col].notna(), np.nan)
        values = values.map(lambda v: v.strip() if isinstance(v, str) else v)
        values = values.mask(values == "")
        col_counts = {}
        if col in quality.allowed_categories:
            bad = values.notna() & ~values.isin(quality.allowed_categories[col])
            col_counts["unknown_category"] = int(bad.sum())
            values = values.mask(bad)
        if col in quality.patterns:
            matches = values.astype(str).str.fullmatch(quality.patterns[col])
            bad = values.notna() & ~matches.fillna(False).astype(bool)
            col_counts["pattern_mismatch"] = int(bad.sum())
            values = values.mask(bad)
        frame[col] = values.astype(object)
        counts[col] = {k: v for k, v in col_counts.items() if v}
    return frame, {k: v for k, v in counts.items() if v}


def load_dataset(path: str | Path, settings: Settings, *, strict: bool = True,
                 ) -> tuple[pd.DataFrame, DataQualityReport]:
    """Read, validate and clean the modelling columns of the source file."""
    d, f, q = settings.data, settings.features, settings.quality
    columns = [d.id_column, d.date_column, d.target, *f.numeric, *f.categorical]
    if settings.governance.segment_column not in columns:
        columns.append(settings.governance.segment_column)
    frame = read_source(path, columns, numeric=f.numeric)
    frame = validate_core(frame, d.target, d.date_column, d.id_column, d.minimum_rows,
                          d.date_format)
    if frame[d.date_column].max() > settings.split.observation_end:
        raise DataValidationError(
            f"Data contains originations after split.observation_end "
            f"({settings.split.observation_end:%Y-%m}); the configured snapshot is inconsistent.")
    frame, invalid = clean_features(frame, q, f.numeric, f.categorical)
    report = DataQualityReport(
        rows=len(frame), columns=columns,
        date_range=(f"{frame[d.date_column].min():%Y-%m}", f"{frame[d.date_column].max():%Y-%m}"),
        target_rate=float(frame[d.target].mean()), invalid_counts=invalid,
        missing_fraction={c: round(float(frame[c].isna().mean()), 6)
                          for c in [*f.numeric, *f.categorical]})
    for col, rules in invalid.items():
        fraction = sum(rules.values()) / len(frame)
        if fraction > q.max_invalid_fraction:
            message = (f"Column '{col}' has {fraction:.2%} invalid values ({rules}), above the "
                       f"{q.max_invalid_fraction:.2%} tolerance.")
            if strict:
                raise DataValidationError(message)
            report.warnings.append(message)
    for col in f.model_features:
        share = float(frame[col].value_counts(normalize=True, dropna=False).iloc[0])
        if share >= q.near_constant_threshold:
            report.near_constant[col] = share
            message = f"Feature '{col}' is near-constant (top value share {share:.4%})."
            if strict:
                raise DataValidationError(message + " Remove it from the feature configuration.")
            report.warnings.append(message)
    for message in report.warnings:
        LOGGER.warning(message)
    return frame, report


def vintage_profile(frame: pd.DataFrame, date_column: str, target: str,
                    maturity_cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rows and observed default rate by origination month (evidence for maturity rules)."""
    profile = (frame.groupby(date_column).agg(loans=(target, "size"),
                                              default_rate=(target, "mean")).reset_index())
    if maturity_cutoff is not None:
        profile["matured"] = profile[date_column] <= maturity_cutoff
    return profile


# --------------------------------------------------------------------------- partitioning


def months_before(timestamp: pd.Timestamp, months: int) -> pd.Timestamp:
    return (timestamp - pd.DateOffset(months=months)).to_period("M").to_timestamp()


def row_boundary(dates: pd.Series, share: float) -> pd.Timestamp:
    """First month of the later block, chosen so the earlier block holds ~``share`` of rows.

    Whole months always stay in one block. The boundary nearest the requested row share is
    chosen among the months that leave both blocks non-empty.
    """
    counts = dates.value_counts().sort_index()
    if len(counts) < 2:
        raise DataValidationError("At least two distinct origination months are required.")
    before = counts.cumsum().shift(fill_value=0) / counts.sum()
    candidates = before.iloc[1:]
    return pd.Timestamp((candidates - share).abs().idxmin())


@dataclass
class Partitions:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    excluded_immature: int
    excluded_embargo: int
    boundaries: dict[str, str]

    @property
    def development(self) -> pd.DataFrame:
        return pd.concat([self.train, self.validation], ignore_index=True)

    def summary(self, date_column: str, target: str) -> pd.DataFrame:
        rows = []
        total = len(self.train) + len(self.validation) + len(self.test)
        for name, part in (("train", self.train), ("validation", self.validation),
                           ("test", self.test)):
            rows.append({"partition": name, "rows": len(part), "share_of_modelled_rows":
                         len(part) / total, "first_month": f"{part[date_column].min():%Y-%m}",
                         "last_month": f"{part[date_column].max():%Y-%m}",
                         "default_rate": float(part[target].mean())})
        return pd.DataFrame(rows)


def temporal_partitions(frame: pd.DataFrame, split: SplitConfig, date_column: str,
                        target: str) -> Partitions:
    """Outcome-maturity filter, then an as-of deployment design.

    1. Keep loans issued at least ``maturity_months`` before ``observation_end`` (the data
       snapshot), so outcomes are not dominated by early resolutions (right-censoring).
    2. The test window is the most recent ``test_fraction`` of matured rows (whole months).
    3. Development data ends ``label_embargo_months`` before the test window starts, so every
       development outcome would already have been observable when the test decisions were
       made: no label from the future reaches training, selection or calibration.
    4. Validation is the most recent ``validation_fraction`` of development rows, optionally
       separated from training by ``validation_gap_months``.
    """
    maturity_cutoff = months_before(split.observation_end, split.maturity_months)
    matured = frame[frame[date_column] <= maturity_cutoff]
    excluded_immature = len(frame) - len(matured)
    if matured.empty:
        raise DataValidationError("No loans are old enough to satisfy the maturity rule.")
    test_start = row_boundary(matured[date_column], 1 - split.test_fraction)
    test = matured[matured[date_column] >= test_start]
    development_end = months_before(test_start, split.label_embargo_months + 1)
    development = matured[matured[date_column] <= development_end]
    excluded_embargo = len(matured) - len(test) - len(development)
    if development.empty:
        raise DataValidationError("The label embargo leaves no development data.")
    validation_start = row_boundary(development[date_column], 1 - split.validation_fraction)
    train_end = months_before(validation_start, split.validation_gap_months + 1)
    train = development[development[date_column] <= train_end]
    validation = development[development[date_column] >= validation_start]
    excluded_embargo += len(development) - len(train) - len(validation)
    for name, part in (("train", train), ("validation", validation), ("test", test)):
        if len(part) < split.min_partition_rows:
            raise DataValidationError(
                f"Partition '{name}' has {len(part)} rows, below min_partition_rows "
                f"({split.min_partition_rows}).")
        if part[target].nunique() < 2:
            raise DataValidationError(f"Partition '{name}' contains a single target class.")
    boundaries = {"maturity_cutoff": f"{maturity_cutoff:%Y-%m}",
                  "development_end": f"{development_end:%Y-%m}",
                  "validation_start": f"{validation_start:%Y-%m}",
                  "test_start": f"{test_start:%Y-%m}"}
    return Partitions(train.copy(), validation.copy(), test.copy(), excluded_immature,
                      excluded_embargo, boundaries)


def chronological_split(frame: pd.DataFrame, date_column: str = "issue_d",
                        validation_fraction: float = 0.15, test_fraction: float = 0.15
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simple train/validation/test split by row share, keeping each date in one partition.

    Kept for exploratory use; the production pipeline uses :func:`temporal_partitions`, which
    adds the maturity rule and label embargo.
    """
    if validation_fraction <= 0 or test_fraction <= 0 or validation_fraction + test_fraction >= 0.5:
        raise ValueError("Invalid chronological split fractions.")
    dates = pd.to_datetime(frame[date_column])
    counts = dates.value_counts().sort_index()
    if len(counts) < 3:
        raise DataValidationError("At least three distinct origination dates are required.")
    before = (counts.cumsum().shift(fill_value=0) / counts.sum()).to_numpy()
    n = len(counts)
    val_idx = int(np.argmin(np.abs(before[1:] - (1 - validation_fraction - test_fraction)))) + 1
    test_idx = int(np.argmin(np.abs(before[1:] - (1 - test_fraction)))) + 1
    val_idx = min(max(val_idx, 1), n - 2)
    test_idx = min(max(test_idx, val_idx + 1), n - 1)
    val_start, test_start = counts.index[val_idx], counts.index[test_idx]
    train = frame[dates < val_start].copy()
    validation = frame[(dates >= val_start) & (dates < test_start)].copy()
    test = frame[dates >= test_start].copy()
    return train, validation, test
