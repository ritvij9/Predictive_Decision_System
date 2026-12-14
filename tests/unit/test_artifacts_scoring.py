import json
import shutil

import numpy as np
import pandas as pd
import pytest

from credit_decisions.artifacts import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    environment_info,
    load_bundle,
)
from credit_decisions.data import DataIntegrityError, DataValidationError
from credit_decisions.decision import APPROVE, DECLINE, REVIEW
from credit_decisions.scoring import score_applicants
from credit_decisions.synthetic import make_applicants


def test_environment_info_lists_packages():
    info = environment_info()
    assert info["python"]
    assert info["packages"]["scikit-learn"]
    assert info["packages"]["pandas"]


def test_bundle_roundtrip_and_metadata(trained_run):
    bundle = load_bundle(trained_run["model_dir"])
    meta = json.loads((trained_run["model_dir"] / METADATA_FILENAME).read_text())
    assert meta["model_sha256"] == bundle.metadata["model_sha256"]
    assert meta["features"] == bundle.features
    assert meta["config_fingerprint_sha256"]
    assert meta["data_sha256"]
    assert "Not validated" in meta["intended_use"]
    assert "zip_code" not in bundle.features


def test_tampered_or_unverified_bundle_rejected(trained_run, tmp_path):
    copy = tmp_path / "model"
    shutil.copytree(trained_run["model_dir"], copy)
    with (copy / MODEL_FILENAME).open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(DataIntegrityError, match="does not match"):
        load_bundle(copy)
    (copy / METADATA_FILENAME).unlink()
    with pytest.raises(DataIntegrityError, match="Metadata file missing"):
        load_bundle(copy / MODEL_FILENAME)
    with pytest.raises(FileNotFoundError):
        load_bundle(tmp_path / "absent.joblib")


def test_score_applicants_outputs_decisions_and_reasons(trained_run):
    bundle = load_bundle(trained_run["model_dir"])
    applicants = make_applicants(n=40, seed=3)
    scored = score_applicants(bundle, applicants)
    assert list(scored["application_id"]) == list(applicants["application_id"])
    assert set(scored["decision"]) <= {APPROVE, REVIEW, DECLINE}
    assert ((scored["pd"] > 0) & (scored["pd"] < 1)).all()
    assert (scored["decision"] == REVIEW).sum() <= int(0.10 * len(applicants))
    declined = scored[scored["decision"] == DECLINE]
    assert (declined["reason_1"] != "").all()
    assert scored["model_version"].str.len().eq(12).all()
    # Deterministic
    again = score_applicants(bundle, applicants)
    assert np.allclose(scored["pd"], again["pd"])


def test_scoring_matches_model_and_flags_invalid_inputs(trained_run):
    bundle = load_bundle(trained_run["model_dir"])
    applicants = make_applicants(n=5, seed=4)
    applicants.loc[0, "dti_n"] = 999      # sentinel -> missing
    applicants.loc[1, "purpose"] = "crypto"
    scored = score_applicants(bundle, applicants, with_reasons=False)
    assert scored.loc[0, "inputs_set_to_missing"] == "dti_n"
    assert scored.loc[1, "inputs_set_to_missing"] == "purpose"
    assert "reason_1" not in scored.columns


def test_scoring_rejects_missing_columns_and_exposure(trained_run):
    bundle = load_bundle(trained_run["model_dir"])
    applicants = make_applicants(n=3)
    with pytest.raises(DataValidationError, match="missing required columns"):
        score_applicants(bundle, applicants.drop(columns=["fico_n"]))
    bad = applicants.copy()
    bad.loc[0, "loan_amnt"] = np.nan
    with pytest.raises(DataValidationError, match="loan amount"):
        score_applicants(bundle, bad)
    with pytest.raises(DataValidationError, match="no rows"):
        score_applicants(bundle, applicants.iloc[:0])


def test_scoring_accepts_string_csv_input(trained_run, tmp_path):
    bundle = load_bundle(trained_run["model_dir"])
    path = tmp_path / "apps.csv"
    make_applicants(n=6).to_csv(path, index=False)
    applicants = pd.read_csv(path, dtype=str)
    assert len(score_applicants(bundle, applicants)) == 6
