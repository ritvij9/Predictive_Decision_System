"""Exposure-based loan economics and approve / review / decline policies.

Everything in this module is an *offline simulation under explicit assumptions*. Values are
computed from historical outcomes of loans that were actually approved; they are not
measurements of business impact and are not causal estimates of a policy change.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .config import DecisionConfig

APPROVE, REVIEW, DECLINE = "approve", "review", "decline"
REVIEW_SCENARIOS = ("reviewers_decline_all", "reviewers_approve_all", "perfect_reviewers")


# --------------------------------------------------------------------------- legacy helpers


def break_even_threshold(benefit_if_repaid, loss_if_default):
    """PD at which approving has zero expected value: benefit / (benefit + loss).

    Scalars or per-loan arrays are accepted. A non-positive benefit means approval can never
    pay, giving a threshold of 0.
    """
    benefit = np.asarray(benefit_if_repaid, dtype=float)
    loss = np.asarray(loss_if_default, dtype=float)
    if (loss <= 0).any():
        raise ValueError("Loss if default must be positive.")
    if benefit.ndim == 0 and benefit <= 0:
        raise ValueError("Benefit and loss assumptions must both be positive.")
    threshold = np.clip(benefit, 0, None) / (np.clip(benefit, 0, None) + loss)
    return float(threshold) if threshold.ndim == 0 else threshold


def _validate(y_true, probabilities) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if len(y) == 0 or len(y) != len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Labels and valid probabilities must have equal non-zero length.")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Labels must be binary (0/1).")
    return y.astype(int), p


def evaluate_policy(y_true, probabilities, benefit_if_repaid, loss_if_default, threshold
                    ) -> dict[str, float]:
    """Approve when PD < threshold; realized value is +benefit if repaid, -loss if default.

    ``benefit_if_repaid``, ``loss_if_default`` and ``threshold`` may be scalars or per-loan
    arrays (for exposure-based economics).
    """
    y, p = _validate(y_true, probabilities)
    t = np.broadcast_to(np.asarray(threshold, dtype=float), p.shape)
    benefit = np.broadcast_to(np.asarray(benefit_if_repaid, dtype=float), p.shape)
    loss = np.broadcast_to(np.asarray(loss_if_default, dtype=float), p.shape)
    if ((t < 0) | (t > 1)).any() or (loss <= 0).any():
        raise ValueError("Invalid threshold or economic assumptions.")
    approve = p < t
    realized = np.where(y == 0, benefit, -loss)[approve]
    return {"threshold": float(np.mean(t)), "approval_rate": float(approve.mean()),
            "approved_count": int(approve.sum()),
            "defaults_among_approved": int(y[approve].sum()),
            "default_rate_among_approved": float(y[approve].mean()) if approve.any() else 0.0,
            "realized_simulated_value_usd": float(realized.sum()),
            "value_per_applicant_usd": float(realized.sum() / len(y))}


def threshold_sweep(y_true, probabilities, benefit_if_repaid, loss_if_default,
                    thresholds: list[float] | None = None) -> pd.DataFrame:
    """Policy outcomes across flat thresholds. Run it on validation data, never on test."""
    candidates = list(np.round(np.linspace(0.01, 0.99, 99), 4)) if thresholds is None \
        else list(thresholds)
    rows = [evaluate_policy(y_true, probabilities, benefit_if_repaid, loss_if_default, float(t))
            for t in candidates]
    return pd.DataFrame(rows, columns=["threshold", "approval_rate", "approved_count",
                                       "defaults_among_approved", "default_rate_among_approved",
                                       "realized_simulated_value_usd",
                                       "value_per_applicant_usd"])


# --------------------------------------------------------------------------- economics


@dataclass(frozen=True)
class LoanEconomics:
    """Lifetime economics of approving one loan of size ``A`` (all assumptions).

    * repaid:    gain = margin_if_repaid_rate * A - operating_cost
    * defaulted: loss = (loss_given_default * exposure_at_default_fraction
                         - income_before_default_rate) * A + operating_cost
    * expected value of approval = (1 - PD) * gain - PD * loss

    Pricing is flat: every approved loan earns the same margin rate, because the incumbent's
    risk-based interest rate is a lender output that is deliberately excluded.
    """

    margin_if_repaid_rate: float
    exposure_at_default_fraction: float
    loss_given_default: float
    operating_cost_per_loan_usd: float = 0.0
    review_cost_per_application_usd: float = 0.0
    income_before_default_rate: float = 0.0

    def __post_init__(self) -> None:
        if self.net_loss_rate <= 0:
            raise ValueError("loss_given_default * exposure_at_default_fraction must exceed "
                             "income_before_default_rate.")

    @property
    def net_loss_rate(self) -> float:
        return (self.loss_given_default * self.exposure_at_default_fraction
                - self.income_before_default_rate)

    @classmethod
    def from_config(cls, config: DecisionConfig) -> LoanEconomics:
        return cls(config.margin_if_repaid_rate, config.exposure_at_default_fraction,
                   config.loss_given_default, config.operating_cost_per_loan_usd,
                   config.review_cost_per_application_usd, config.income_before_default_rate)

    def replace(self, **changes) -> LoanEconomics:
        return LoanEconomics(**{**asdict(self), **changes})

    def gain_if_repaid(self, exposure) -> np.ndarray:
        return self.margin_if_repaid_rate * np.asarray(exposure, dtype=float) \
            - self.operating_cost_per_loan_usd

    def loss_if_default(self, exposure) -> np.ndarray:
        return self.net_loss_rate * np.asarray(exposure, dtype=float) \
            + self.operating_cost_per_loan_usd

    def break_even_pd(self, exposure) -> np.ndarray:
        exposure = np.asarray(exposure, dtype=float)
        if (exposure <= 0).any() or not np.isfinite(exposure).all():
            raise ValueError("Exposure must be positive and finite.")
        return np.atleast_1d(break_even_threshold(self.gain_if_repaid(exposure),
                                                  self.loss_if_default(exposure)))

    def expected_value(self, pd_, exposure) -> np.ndarray:
        p = np.asarray(pd_, dtype=float)
        return (1 - p) * self.gain_if_repaid(exposure) - p * self.loss_if_default(exposure)

    def realized_value(self, y, exposure) -> np.ndarray:
        """Simulated value of approving each loan given its historical outcome."""
        return np.where(np.asarray(y) == 0, self.gain_if_repaid(exposure),
                        -self.loss_if_default(exposure))


# --------------------------------------------------------------------------- policy


@dataclass(frozen=True)
class DecisionPolicy:
    """Approve / review / decline around each applicant's break-even PD.

    * PD below break-even - band -> approve; above break-even + band -> decline.
    * Inside the band -> manual review, limited to ``review_capacity_fraction`` of the batch.
      Applicants closest to break-even (the most uncertain decisions) are reviewed first;
      band applicants beyond capacity fall back to the automatic break-even rule.
    """

    economics: LoanEconomics
    review_band: float
    review_capacity_fraction: float

    def decide(self, pd_, exposure, enforce_capacity: bool = True) -> pd.DataFrame:
        p = np.asarray(pd_, dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError("PD values must lie in [0, 1].")
        break_even = self.economics.break_even_pd(exposure)
        distance = p - break_even
        decision = np.where(distance < 0, APPROVE, DECLINE).astype(object)
        in_band = np.abs(distance) <= self.review_band
        capacity = int(np.floor(self.review_capacity_fraction * len(p)))
        if not enforce_capacity:
            capacity = int(in_band.sum())
        if capacity > 0 and in_band.any():
            candidates = np.flatnonzero(in_band)
            order = candidates[np.argsort(np.abs(distance[candidates]), kind="stable")]
            decision[order[:capacity]] = REVIEW
        return pd.DataFrame({"pd": p, "break_even_pd": break_even,
                             "expected_value_usd": self.economics.expected_value(p, exposure),
                             "decision": decision, "in_review_band": in_band})

    def to_dict(self) -> dict:
        return {"economics": asdict(self.economics), "review_band": self.review_band,
                "review_capacity_fraction": self.review_capacity_fraction}

    @classmethod
    def from_dict(cls, values: dict) -> DecisionPolicy:
        return cls(LoanEconomics(**values["economics"]), float(values["review_band"]),
                   float(values["review_capacity_fraction"]))


def calibrate_review_band(pd_, exposure, economics: LoanEconomics,
                          capacity_fraction: float) -> float:
    """Band half-width (in PD) that would place ``capacity_fraction`` of validation applicants
    in the review band. Learned on validation data only."""
    if capacity_fraction <= 0:
        return 0.0
    distance = np.abs(np.asarray(pd_, dtype=float) - economics.break_even_pd(exposure))
    return float(np.quantile(distance, capacity_fraction))


# --------------------------------------------------------------------------- simulation


def simulate_decisions(y, decisions, exposure, economics: LoanEconomics,
                       review_scenario: str = "reviewers_decline_all") -> dict[str, float]:
    """Realized simulated outcome of a set of decisions on historical outcomes."""
    y = np.asarray(y, dtype=int)
    decisions = np.asarray(decisions, dtype=object)
    exposure = np.asarray(exposure, dtype=float)
    if review_scenario not in REVIEW_SCENARIOS:
        raise ValueError(f"Unknown review scenario: {review_scenario}")
    review = decisions == REVIEW
    approved = decisions == APPROVE
    if review_scenario == "reviewers_approve_all":
        approved = approved | review
    elif review_scenario == "perfect_reviewers":
        approved = approved | (review & (y == 0))
    value = economics.realized_value(y, exposure)
    total = float(value[approved].sum() - review.sum()
                  * economics.review_cost_per_application_usd)
    return {"applications": int(len(y)), "approved": int(approved.sum()),
            "reviewed": int(review.sum()), "approval_rate": float(approved.mean()),
            "review_rate": float(review.mean()),
            "defaults_among_approved": int(y[approved].sum()),
            "default_rate_among_approved": float(y[approved].mean()) if approved.any() else 0.0,
            "approved_exposure_usd": float(exposure[approved].sum()),
            "simulated_value_usd": total, "simulated_value_per_application_usd": total / len(y)}


def best_score_cutoff(score, y, exposure, economics: LoanEconomics,
                      higher_is_safer: bool = True) -> float:
    """Value-maximizing approval cut-off on a single score (e.g. FICO), found on validation."""
    score = np.asarray(score, dtype=float)
    value = economics.realized_value(y, exposure)
    order = np.argsort(-score if higher_is_safer else score, kind="stable")
    cumulative = np.concatenate([[0.0], np.cumsum(value[order])])
    sorted_scores = score[order]
    # Only cut between distinct score values so the rule is reproducible.
    valid = np.concatenate([[True], sorted_scores[1:] != sorted_scores[:-1], [True]])
    best = int(np.argmax(np.where(valid, cumulative, -np.inf)))
    if best == 0:
        return float(np.inf if higher_is_safer else -np.inf)
    return float(sorted_scores[best - 1])


def compare_policies(y, pd_, exposure, fico, policy: DecisionPolicy, fico_cutoff: float
                     ) -> pd.DataFrame:
    """Model policy versus meaningful baselines on one labelled sample."""
    economics = policy.economics
    y = np.asarray(y, dtype=int)
    rows = []
    auto = np.where(np.asarray(pd_) < economics.break_even_pd(exposure), APPROVE, DECLINE)
    reviewed = policy.decide(pd_, exposure)["decision"].to_numpy()
    approve_all = np.full(len(y), APPROVE, dtype=object)
    fico_rule = np.where(np.asarray(fico, dtype=float) >= fico_cutoff, APPROVE, DECLINE)
    oracle = np.where((y == 0) & (economics.gain_if_repaid(exposure) > 0), APPROVE, DECLINE)
    entries = [("approve_all (incumbent approvals)", approve_all, "reviewers_decline_all"),
               (f"fico_cutoff (>= {fico_cutoff:g}, tuned on validation)", fico_rule,
                "reviewers_decline_all"),
               ("model_break_even (no review)", auto, "reviewers_decline_all")]
    entries += [(f"model_with_review [{s}]", reviewed, s) for s in REVIEW_SCENARIOS]
    entries.append(("oracle (perfect foresight upper bound)", oracle, "reviewers_decline_all"))
    for name, decisions, scenario in entries:
        rows.append({"policy": name, **simulate_decisions(y, decisions, exposure, economics,
                                                          scenario)})
    table = pd.DataFrame(rows)
    approve_rate = float((auto == APPROVE).mean())
    all_value = table.loc[0, "simulated_value_per_application_usd"]
    random_row = {"policy": "random_approval (same rate as model, expectation)",
                  "applications": len(y), "approval_rate": approve_rate,
                  "simulated_value_per_application_usd": approve_rate * all_value,
                  "simulated_value_usd": approve_rate * all_value * len(y)}
    table = pd.concat([table, pd.DataFrame([random_row])], ignore_index=True)
    table.insert(1, "evidence_type", "offline simulation on approved-loan history")
    return table


def bootstrap_policy_differences(y, pd_, exposure, fico, policy: DecisionPolicy,
                                 fico_cutoff: float, resamples: int, confidence: float,
                                 seed: int) -> pd.DataFrame:
    """Paired bootstrap CIs for per-application value: model versus baselines."""
    economics = policy.economics
    y = np.asarray(y, dtype=int)
    value = economics.realized_value(y, exposure)
    model_approve = np.asarray(pd_) < economics.break_even_pd(exposure)
    fico_approve = np.asarray(fico, dtype=float) >= fico_cutoff
    series = {"model_break_even": np.where(model_approve, value, 0.0),
              "approve_all": value, "fico_cutoff": np.where(fico_approve, value, 0.0)}
    comparisons = {"model_break_even": series["model_break_even"],
                   "approve_all": series["approve_all"], "fico_cutoff": series["fico_cutoff"],
                   "model_minus_approve_all": series["model_break_even"] - value,
                   "model_minus_fico_cutoff": series["model_break_even"] - series["fico_cutoff"]}
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = {name: np.empty(resamples) for name in comparisons}
    for b in range(resamples):
        idx = rng.integers(0, n, n)
        for name, vector in comparisons.items():
            draws[name][b] = vector[idx].mean()
    alpha = (1 - confidence) / 2
    rows = []
    for name, vector in comparisons.items():
        row = {"quantity": f"{name} (value per application, USD)", "estimate": vector.mean()}
        if resamples:
            row.update({"ci_lower": float(np.quantile(draws[name], alpha)),
                        "ci_upper": float(np.quantile(draws[name], 1 - alpha)),
                        "probability_positive": float((draws[name] > 0).mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_analysis(y, pd_, exposure, base: LoanEconomics,
                         grid: dict[str, tuple[float, ...]]) -> pd.DataFrame:
    """Re-derive break-even decisions under alternative economic assumptions."""
    keys = sorted(grid)
    rows = []
    y = np.asarray(y, dtype=int)
    for values in np.array(np.meshgrid(*(grid[k] for k in keys))).T.reshape(-1, len(keys)):
        economics = base.replace(**dict(zip(keys, map(float, values), strict=True)))
        approve = np.asarray(pd_) < economics.break_even_pd(exposure)
        value = economics.realized_value(y, exposure)
        row = dict(zip(keys, map(float, values), strict=True))
        row.update({"median_break_even_pd": float(np.median(economics.break_even_pd(exposure))),
                    "model_approval_rate": float(approve.mean()),
                    "model_default_rate_among_approved":
                        float(y[approve].mean()) if approve.any() else 0.0,
                    "model_value_per_application_usd": float(value[approve].sum() / len(y)),
                    "approve_all_value_per_application_usd": float(value.mean())})
        row["model_minus_approve_all_usd"] = (row["model_value_per_application_usd"]
                                              - row["approve_all_value_per_application_usd"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
