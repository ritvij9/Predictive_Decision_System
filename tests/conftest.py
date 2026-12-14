from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from helpers import DEFAULT_CONFIG, fast_settings

from credit_decisions.config import Settings
from credit_decisions.synthetic import make_loans


@pytest.fixture
def settings() -> Settings:
    return fast_settings()


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("data") / "loans.csv"
    make_loans(n=12000, seed=3).to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory, synthetic_csv):
    """One full pipeline run shared by artifact, scoring and CLI tests."""
    from credit_decisions.pipeline import run_pipeline

    root = tmp_path_factory.mktemp("run")
    result = run_pipeline(DEFAULT_CONFIG, synthetic_csv, root / "reports",
                          model_dir=root / "model", settings=fast_settings())
    return {"result": result, "reports": root / "reports", "model_dir": root / "model"}


@pytest.fixture
def sample_frame():
    """Small labelled frame with parsed dates, for unit tests of preprocessing and splits."""
    rng = np.random.default_rng(7)
    n = 600
    dates = pd.date_range("2015-01-01", periods=60, freq="MS")
    fico = rng.normal(680, 45, n).clip(500, 850)
    dti = rng.uniform(0, 40, n)
    p = 1 / (1 + np.exp(-(-2.5 + (680 - fico) / 70 + dti / 25)))
    return pd.DataFrame({
        "id": [f"L{i}" for i in range(n)], "issue_d": rng.choice(dates, n),
        "Default": rng.binomial(1, p), "revenue": rng.lognormal(10, .5, n), "dti_n": dti,
        "loan_amnt": rng.uniform(1000, 30000, n), "fico_n": fico,
        "experience_c": rng.integers(0, 2, n),
        "emp_length": rng.choice(np.array(["1 year", "5 years", None], dtype=object), n),
        "purpose": rng.choice(["debt_consolidation", "credit_card", "other"], n),
        "home_ownership_n": rng.choice(["RENT", "OWN", "MORTGAGE"], n),
        "addr_state": rng.choice(["CA", "NY", "TX"], n),
        "zip_code": rng.choice(["100xx", "900xx", "700xx"], n)})
