"""Score new loan applications with a saved model bundle."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .artifacts import ModelBundle
from .data import DataValidationError, clean_features
from .explain import reason_codes, risk_contributions


def prepare_applicants(bundle: ModelBundle, applicants: pd.DataFrame
                       ) -> tuple[pd.DataFrame, dict]:
    """Validate required columns and apply the same cleaning rules used in training."""
    required = set(bundle.features) | {bundle.exposure_column}
    missing = sorted(required - set(applicants.columns))
    if missing:
        raise DataValidationError(f"Applicant data is missing required columns: {missing}")
    if applicants.empty:
        raise DataValidationError("Applicant data contains no rows.")
    numeric = [c for c in bundle.numeric if c in required]
    categorical = [c for c in bundle.categorical if c in required]
    cleaned, invalid = clean_features(applicants, bundle.quality, numeric, categorical)
    exposure = cleaned[bundle.exposure_column]
    if exposure.isna().any() or (exposure <= 0).any():
        bad = int((exposure.isna() | (exposure <= 0)).sum())
        raise DataValidationError(
            f"{bad} application(s) have a missing or invalid '{bundle.exposure_column}'; the "
            "loan amount is required to price the decision.")
    return cleaned, invalid


def score_applicants(bundle: ModelBundle, applicants: pd.DataFrame, *,
                     enforce_capacity: bool = True, with_reasons: bool = True) -> pd.DataFrame:
    """Return PD, break-even PD, expected value, decision and reason codes per application.

    Review capacity is enforced within the submitted batch, which should therefore be one
    decision period's applications.
    """
    applicants = applicants.reset_index(drop=True)
    cleaned, _ = prepare_applicants(bundle, applicants)
    pd_ =bundle.model.predict_pd(cleaned)
    decisions = bundle.policy.decide(pd_, cleaned[bundle.exposure_column].to_numpy(float),
                                     enforce_capacity=enforce_capacity)
    result = decisions.set_index(applicants.index)
    for col in ("application_id", "id"):
        if col in applicants.columns:
            result.insert(0, col, applicants[col].to_numpy())
    if with_reasons:
        contributions = risk_contributions(bundle.model, cleaned, bundle.reference)
        reasons = reason_codes(contributions, bundle.reason_text, bundle.reason_top_k,
                               values=cleaned, reference=bundle.reference)
        result = pd.concat([result, reasons], axis=1)
    result["inputs_set_to_missing"] = _invalid_flags(cleaned, applicants, bundle.features)
    result["model_version"] = str(bundle.metadata.get("model_sha256", ""))[:12]
    return result


def _invalid_flags(cleaned: pd.DataFrame, raw: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Comma-separated list of inputs that were present but invalid (set to missing)."""
    mask = cleaned[features].isna().to_numpy() & raw[features].notna().to_numpy()
    names = np.asarray(features, dtype=object)
    return np.asarray([",".join(names[row]) for row in mask], dtype=object)
