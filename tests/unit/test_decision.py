import numpy as np
import pytest

from credit_decisions.decision import (
    APPROVE,
    DECLINE,
    REVIEW,
    DecisionPolicy,
    LoanEconomics,
    best_score_cutoff,
    bootstrap_policy_differences,
    break_even_threshold,
    calibrate_review_band,
    compare_policies,
    evaluate_policy,
    sensitivity_analysis,
    simulate_decisions,
    threshold_sweep,
)

ECON = LoanEconomics(margin_if_repaid_rate=0.12, exposure_at_default_fraction=0.70,
                     loss_given_default=0.90, operating_cost_per_loan_usd=100.0,
                     review_cost_per_application_usd=50.0, income_before_default_rate=0.10)


# ----------------------------------------------------------------------------- legacy API


def test_break_even_threshold():
    assert break_even_threshold(500, 4500) == pytest.approx(0.1)
    assert np.allclose(break_even_threshold([500, -10], [4500, 100]), [0.1, 0.0])
    with pytest.raises(ValueError, match="must both be positive"):
        break_even_threshold(0, 100)
    with pytest.raises(ValueError, match="must be positive"):
        break_even_threshold(10, 0)


def test_policy_rejects_risk_at_or_above_threshold():
    result = evaluate_policy([0, 1, 0], [0.05, 0.20, 0.08], 500, 4500, 0.1)
    assert result["approved_count"] == 2
    assert result["approval_rate"] == pytest.approx(2 / 3)
    assert result["defaults_among_approved"] == 0
    assert result["realized_simulated_value_usd"] == 1000


def test_policy_empty_approvals_is_safe():
    result = evaluate_policy([0, 1], [0.9, 0.8], 500, 4500, 0.1)
    assert result["approved_count"] == 0
    assert result["default_rate_among_approved"] == 0


def test_policy_accepts_per_loan_economics():
    result = evaluate_policy([0, 1], [0.05, 0.05], [100, 200], [1000, 2000], [0.1, 0.1])
    assert result["realized_simulated_value_usd"] == 100 - 2000


@pytest.mark.parametrize(("y", "p", "threshold", "message"), [
    ([0, 2], [0.1, 0.1], 0.1, "binary"),
    ([0, 1], [0.1, 1.1], 0.1, "valid probabilities"),
    ([], [], 0.1, "non-zero length"),
    ([0, 1], [0.1, 0.2], 1.5, "Invalid threshold"),
])
def test_policy_input_validation(y, p, threshold, message):
    with pytest.raises(ValueError, match=message):
        evaluate_policy(y, p, 500, 4500, threshold)


def test_threshold_sweep_rows_and_empty_list():
    assert len(threshold_sweep([0, 1], [0.2, 0.8], 500, 4500, [0.1, 0.5])) == 2
    assert len(threshold_sweep([0, 1], [0.2, 0.8], 500, 4500)) == 99
    empty = threshold_sweep([0, 1], [0.2, 0.8], 500, 4500, [])
    assert len(empty) == 0
    assert "approval_rate" in empty.columns


# ----------------------------------------------------------------------------- economics


def test_loan_economics_hand_computed():
    a = 10_000.0
    assert ECON.gain_if_repaid(a) == pytest.approx(0.12 * a - 100)
    assert ECON.net_loss_rate == pytest.approx(0.9 * 0.7 - 0.1)
    assert ECON.loss_if_default(a) == pytest.approx(0.53 * a + 100)
    expected_pd = 1100 / (1100 + 5400)
    assert ECON.break_even_pd([a])[0] == pytest.approx(expected_pd)
    assert ECON.expected_value(expected_pd, a) == pytest.approx(0, abs=1e-9)
    assert ECON.expected_value(0.0, a) == pytest.approx(1100)
    assert np.allclose(ECON.realized_value([0, 1], [a, a]), [1100, -5400])


def test_small_loans_never_pay_when_cost_exceeds_margin():
    assert ECON.break_even_pd([500.0])[0] == 0.0  # 0.12 * 500 < $100 operating cost
    with pytest.raises(ValueError, match="positive"):
        ECON.break_even_pd([0.0])


def test_economics_rejects_non_positive_net_loss():
    with pytest.raises(ValueError, match="must exceed"):
        ECON.replace(income_before_default_rate=0.7)


# ----------------------------------------------------------------------------- policy


def test_policy_decides_with_band_and_enforces_capacity():
    policy = DecisionPolicy(ECON, review_band=0.05, review_capacity_fraction=0.2)
    exposure = np.full(10, 10_000.0)
    be = ECON.break_even_pd(exposure)[0]
    pd_ = np.array([be - 0.15, be - 0.04, be - 0.01, be + 0.001, be + 0.03,
                    be + 0.2, be - 0.1, be + 0.1, be - 0.03, be + 0.045])
    result = policy.decide(pd_, exposure)
    # capacity = floor(0.2 * 10) = 2 reviews, the two closest to break-even
    assert (result["decision"] == REVIEW).sum() == 2
    assert set(np.flatnonzero(result["decision"] == REVIEW)) == {2, 3}
    # band overflow falls back to the break-even rule
    assert result.loc[1, "decision"] == APPROVE
    assert result.loc[4, "decision"] == DECLINE
    assert result["in_review_band"].sum() == 6
    unlimited = policy.decide(pd_, exposure, enforce_capacity=False)
    assert (unlimited["decision"] == REVIEW).sum() == 6
    with pytest.raises(ValueError, match="PD values"):
        policy.decide([1.2], [1000.0])


def test_policy_roundtrip_dict():
    policy = DecisionPolicy(ECON, 0.03, 0.1)
    assert DecisionPolicy.from_dict(policy.to_dict()) == policy


def test_review_band_fills_capacity_on_validation():
    rng = np.random.default_rng(0)
    pd_ = rng.uniform(0, 0.5, 10000)
    exposure = rng.uniform(2000, 30000, 10000)
    band = calibrate_review_band(pd_, exposure, ECON, 0.10)
    in_band = np.abs(pd_ - ECON.break_even_pd(exposure)) <= band
    assert in_band.mean() == pytest.approx(0.10, abs=0.002)
    assert calibrate_review_band(pd_, exposure, ECON, 0.0) == 0.0


def test_simulate_decisions_review_scenarios_hand_computed():
    y = np.array([0, 1, 0, 1])
    decisions = np.array([APPROVE, APPROVE, REVIEW, REVIEW], dtype=object)
    exposure = np.full(4, 10_000.0)
    gain, loss, review_cost = 1100.0, 5400.0, 50.0
    decline_all = simulate_decisions(y, decisions, exposure, ECON, "reviewers_decline_all")
    assert decline_all["simulated_value_usd"] == pytest.approx(gain - loss - 2 * review_cost)
    approve_all = simulate_decisions(y, decisions, exposure, ECON, "reviewers_approve_all")
    assert approve_all["simulated_value_usd"] == pytest.approx(2 * gain - 2 * loss - 100)
    perfect = simulate_decisions(y, decisions, exposure, ECON, "perfect_reviewers")
    assert perfect["simulated_value_usd"] == pytest.approx(2 * gain - loss - 100)
    assert perfect["approved"] == 3
    assert perfect["reviewed"] == 2
    with pytest.raises(ValueError, match="Unknown review scenario"):
        simulate_decisions(y, decisions, exposure, ECON, "magic")


def test_best_score_cutoff_maximizes_value_without_splitting_ties():
    score = np.array([800, 750, 750, 700, 650])
    y = np.array([0, 0, 0, 1, 1])
    exposure = np.full(5, 10_000.0)
    assert best_score_cutoff(score, y, exposure, ECON) == 750
    assert best_score_cutoff(score, np.ones(5, int), exposure, ECON) == np.inf


def test_compare_policies_and_bootstrap():
    rng = np.random.default_rng(1)
    n = 4000
    pd_ = rng.uniform(0.02, 0.5, n)
    y = rng.binomial(1, pd_)
    exposure = rng.uniform(2000, 30000, n)
    fico = 760 - 300 * pd_ + rng.normal(0, 20, n)
    policy = DecisionPolicy(ECON, 0.02, 0.1)
    table = compare_policies(y, pd_, exposure, fico, policy, 700)
    assert len(table) == 8
    assert (table["evidence_type"].str.contains("simulation")).all()
    by_name = table.set_index("policy")["simulated_value_per_application_usd"]
    oracle = by_name[[i for i in by_name.index if i.startswith("oracle")][0]]
    assert oracle == by_name.max()
    ci = bootstrap_policy_differences(y, pd_, exposure, fico, policy, 700, 50, 0.9, 0)
    row = ci.set_index("quantity").loc["model_minus_approve_all (value per application, USD)"]
    assert row.ci_lower <= row.estimate <= row.ci_upper
    assert row.probability_positive > 0.9
    no_ci = bootstrap_policy_differences(y, pd_, exposure, fico, policy, 700, 0, 0.9, 0)
    assert "ci_lower" not in no_ci.columns


def test_sensitivity_grid_covers_all_combinations():
    rng = np.random.default_rng(2)
    pd_ = rng.uniform(0.02, 0.5, 1000)
    y = rng.binomial(1, pd_)
    grid = {"margin_if_repaid_rate": (0.08, 0.16), "loss_given_default": (0.8, 1.0)}
    table = sensitivity_analysis(y, pd_, np.full(1000, 10_000.0), ECON, grid)
    assert len(table) == 4
    low, high = table.iloc[0], table.iloc[-1]
    assert high["median_break_even_pd"] > low["median_break_even_pd"]
    assert (table["model_minus_approve_all_usd"] == table["model_value_per_application_usd"]
            - table["approve_all_value_per_application_usd"]).all()
