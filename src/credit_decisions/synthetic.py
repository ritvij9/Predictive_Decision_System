"""Synthetic loans with the source schema, for tests and the offline demonstration.

The data are randomly generated from a hand-written risk formula. They contain no real
borrower information and carry no empirical meaning; never report results computed on them
as evidence about credit risk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EMP_LENGTHS = ["< 1 year", "1 year", "2 years", "3 years", "4 years", "5 years", "6 years",
               "7 years", "8 years", "9 years", "10+ years", "NI"]
PURPOSES = {"debt_consolidation": 0.58, "credit_card": 0.22, "home_improvement": 0.06,
            "other": 0.06, "major_purchase": 0.03, "small_business": 0.02, "medical": 0.02,
            "car": 0.01}
PURPOSE_EFFECT = {"small_business": 0.6, "medical": 0.2, "other": 0.15, "credit_card": -0.15,
                  "car": -0.1}
HOME = {"MORTGAGE": 0.49, "RENT": 0.40, "OWN": 0.11}
STATE_ZIPS = {"CA": ["900xx", "945xx", "917xx"], "TX": ["750xx", "770xx"],
              "NY": ["100xx", "112xx"], "FL": ["331xx", "336xx"], "IL": ["606xx"],
              "NJ": ["070xx"], "PA": ["190xx"], "GA": ["300xx"], "OH": ["430xx"],
              "WA": ["980xx"]}
STATE_EFFECT = {"FL": 0.12, "NY": 0.08, "WA": -0.12, "GA": 0.05}


def _features(rng: np.random.Generator, n: int) -> pd.DataFrame:
    states = rng.choice(list(STATE_ZIPS), n, p=[.2, .14, .14, .12, .08, .07, .07, .07, .06, .05])
    zips = np.array([rng.choice(STATE_ZIPS[s]) for s in states])
    return pd.DataFrame({
        "revenue": np.round(rng.lognormal(11.1, 0.5, n).clip(6000, 2_000_000), 0),
        "dti_n": np.round(rng.gamma(4.0, 4.5, n).clip(0, 60), 2),
        "loan_amnt": (np.round(rng.uniform(1000, 35000, n) / 25) * 25).astype(int),
        "fico_n": np.round(rng.normal(698, 30, n).clip(612, 847.5) * 2) / 2,
        "experience_c": 1,
        "emp_length": rng.choice(EMP_LENGTHS, n),
        "purpose": rng.choice(list(PURPOSES), n, p=list(PURPOSES.values())),
        "home_ownership_n": rng.choice(list(HOME), n, p=list(HOME.values())),
        "addr_state": states, "zip_code": zips})


def _default_probability(frame: pd.DataFrame) -> np.ndarray:
    logit = (-1.45 - (frame["fico_n"] - 698) / 28 + (frame["dti_n"].clip(0, 60) - 18) / 22
             + 0.25 * np.log(frame["loan_amnt"] / 12000)
             - 0.3 * np.log(frame["revenue"] / 65000)
             + frame["purpose"].map(PURPOSE_EFFECT).fillna(0)
             + frame["home_ownership_n"].map({"RENT": 0.15, "MORTGAGE": -0.1}).fillna(0)
             + frame["addr_state"].map(STATE_EFFECT).fillna(0))
    return 1 / (1 + np.exp(-logit.to_numpy(float)))


def make_loans(n: int = 6000, seed: int = 7, start: str = "2007-06", end: str = "2018-12",
               sentinel_rate: float = 0.002) -> pd.DataFrame:
    """Synthetic historical loans in the source file's column layout."""
    rng = np.random.default_rng(seed)
    months = pd.period_range(start, end, freq="M").to_timestamp()
    weights = np.linspace(1.0, 6.0, len(months))
    dates = np.sort(rng.choice(months, n, p=weights / weights.sum()))
    frame = _features(rng, n)
    frame["Default"] = rng.binomial(1, _default_probability(frame))
    frame.loc[rng.random(n) < sentinel_rate, "dti_n"] = 999.0
    frame.insert(0, "issue_d", pd.DatetimeIndex(dates).strftime("%b-%Y"))
    frame.insert(0, "id", np.arange(10_000_000, 10_000_000 + n))
    frame["title"] = frame["purpose"].str.replace("_", " ").str.capitalize()
    frame["desc"] = ""
    return frame


def make_applicants(n: int = 25, seed: int = 11) -> pd.DataFrame:
    """Synthetic new applications (no outcome, no origination date)."""
    rng = np.random.default_rng(seed)
    frame = _features(rng, n).drop(columns=["experience_c"])
    frame.insert(0, "application_id", [f"APP-{i:05d}" for i in range(1, n + 1)])
    return frame
