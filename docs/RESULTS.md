# Results

All figures come from one run of `credit-decisions train` with `config/default.yaml` on the
verified source file (`reports/generated/run_summary.json`, `report.md`). They are offline,
historical and assumption-based. Two full runs on 2026-12-14 produced identical metrics,
policy values, bootstrap intervals and backtest results. Every headline figure was also
recomputed independently from the saved model and the raw file with scikit-learn's metric
functions: AUC 0.6474, Brier 0.1531, ECE 0.0275, top decile 0.334 predicted vs 0.370 observed,
+$530.30 vs approve-all and +$27.35 vs FICO ≥ 707.

| Run attribute | Value |
|---|---|
| Data SHA-256 | `207d65b2712f775a91404496ab27c786ac0da6b0f977f849e6d5d8149e925acc` (verified) |
| Config fingerprint | `249e2429bd4eb8ceffa011915413510ff325f6e239313d7019dbd9f18a72d0d3` |
| Environment | Python 3.14.3, scikit-learn 1.10.0, pandas 3.1.2, numpy 2.5.5 (Windows 11) |
| Runtime | about 50 seconds end to end |

## Data

- 1,347,681 loans, 2007-06 to 2018-12; overall default rate 19.98%.
- Quality: 38 `dti_n = 999` placeholder codes set to missing; no other rule violations; no
  near-constant model features.
- 518,334 loans issued after 2015-12 excluded as immature (right-censored); 637,266 matured
  loans excluded by the 36-month label embargo.
- Partitions: train 61,054 (2007-06 to 2012-06), validation 16,133 (2012-07 to 2012-09),
  test 114,894 (2015-10 to 2015-12). Leakage checks passed: disjoint IDs, ordered partitions,
  36 whole months between development and test.

## Model selection (validation)

| Candidate | AUC | AP | Brier (recalibrated) |
|---|---|---|---|
| **Gradient boosting (lr 0.05, 15 leaves) — selected** | 0.6662 | 0.2722 | 0.13089 |
| Random forest (depth 10) | 0.6660 | 0.2698 | 0.13090 |
| Gradient boosting (lr 0.1, 15 leaves) | 0.6647 | 0.2709 | 0.1310 |
| Logistic regression (C = 0.01) | 0.6605 | 0.2717 | 0.1312 |

The candidates are close. The full table of 8 candidates is in
`validation_model_comparison.csv`.

**Evaluation-population caveat.** The source file has no loan-term field. The test window's
36-month loans had reached their final scheduled payment by the snapshot. Any 60-month loans
appear only if they had already been charged off or prepaid, so test metrics and the test
default rate may be biased in an unmeasurable direction and size. For the same reason,
development labels of any 60-month loans issued from 2010-11 onwards were not observable at
test start. See [METHODOLOGY.md](METHODOLOGY.md#outcome-maturity-right-censoring).

**Exact evaluation method.**
- **Test window:** the 114,894 loans issued 2015-10 to 2015-12, scored once by the saved
  bundle: the scorer refitted on 2007-06 to 2012-09, with a Platt map learned on 2012-07 to
  2012-09.
- **Metrics:**
  - ROC-AUC, Brier and log loss from scikit-learn;
  - ECE = row-weighted mean |observed − mean predicted| over 10 equal-count PD bins;
  - calibration slope/intercept from a logistic fit of the outcome on logit(PD);
  - 95% CIs from 500 loan-level bootstrap resamples (seed 42).
- **Simulated values:** realized value of approved loans divided by all 114,894 applications.
  Each loan's break-even PD comes from its amount and the configured assumptions.

## Held-out test performance (Oct–Dec 2015, 114,894 loans, 19.9% defaults)

| Metric | Calibrated PD | 95% CI |
|---|---|---|
| ROC-AUC / Gini | 0.647 / 0.295 | AUC 0.643–0.651 |
| KS statistic | 0.207 | |
| Average precision | 0.303 | 0.298–0.308 |
| Brier score | 0.1531 | 0.1519–0.1545 |
| Log loss | 0.479 | |
| Expected calibration error | 0.028 | |
| Calibration slope / mean PD vs observed | 0.91 / 0.172 vs 0.199 | |

**Calibration drift.** PDs are under-predicted by 2.8 points on average. Calibration was
learned in 2012 (default rate 16.5%), while the 2015 test window defaulted at 19.9%. The
uncalibrated score happens to be closer on test (ECE 0.014), but that could not have been
known at decision time without test labels, so the pre-specified calibration is reported.
Score PSI from validation to test is 0.009, so the applicant mix barely moved: the drift is in
the outcome rate, which is a monitoring and recalibration issue.

**Stability over time (rolling-origin backtest, design fixed in advance):**

| Origin | Development data | Rows | Test AUC | Mean PD | Observed |
|---|---|---|---|---|---|
| 2012-10 | 2007-06 to 2009-09 | 6,349 | 0.593 | 0.162 | 0.155 |
| 2013-10 | 2007-06 to 2010-09 | 17,019 | 0.616 | 0.175 | 0.155 |
| 2014-10 | 2007-06 to 2011-09 | 35,914 | 0.624 | 0.188 | 0.194 |
| 2015-10 | 2007-06 to 2012-09 | 77,187 | 0.647 | 0.172 | 0.199 |

Discrimination improves steadily as more observable history accumulates. Calibration-in-the-
large swings in both directions (−2.1 to +2.8 points), which is why monitoring is required.

**Leakage ablation** (`config/ablation_no_embargo.yaml`, development data up to 2015-09):
test AUC 0.673, ECE 0.006, simulated value $209 per application (reproduced exactly on the
final code). That is materially better than the embargoed 0.647, 0.028 and $138. The
no-embargo run trains on 562,392 loans up to 2015-04 instead of 61,054; neither the extra
volume nor the recency was available at decision time, because those outcomes were not yet
known. The gap is the overstatement a leaky design would report.

## Decisions (test window, simulation)

Default assumptions: margin 12%, EAD 70%, LGD 90%, pre-default income 10%, $100 operating
cost, $50 review cost, 10% review capacity. Median break-even PD 0.172; review band ±0.011.

| Policy | Approval | Default rate of approved | Value / application |
|---|---|---|---|
| Approve all (incumbent approvals, flat pricing) | 100% | 19.9% | −$393 |
| FICO ≥ 707 (tuned on validation) | 31.6% | 13.1% | $110 |
| Model, break-even only | 52.8% | 14.0% | $138 |
| Model + review, reviewers decline all | 47.9% (+9.5% reviewed) | 13.5% | $143 |
| Model + review, reviewers approve all | 57.4% | 14.5% | $115 |
| Model + review, perfect reviewers (bound) | 55.5% | 11.6% | $261 |
| Random approval at the model's rate | 52.8% | ≈19.9% | −$207 |
| Perfect foresight (bound) | 80.1% | 0% | $1,280 |

Paired bootstrap (500 resamples, 95% CI): model minus approve-all **+$530 (+$509 to +$551)**;
model minus FICO cut-off **+$27 (+$14 to +$40)**. The model beats the FICO cut-off mainly by
approving more applicants (52.8% vs 31.6%) at a similar default rate.

**Sensitivity:** across all 27 combinations of margin {8, 12, 16%} × LGD {75, 90, 100%} ×
EAD {55, 70, 85%}, the model's simulated value exceeds approve-all by between +$35 and
+$1,541 per application, with model approval rates between 12.6% and 94.2%. The direction of
the result is robust; its size is assumption-driven.

These are simulations on loans the incumbent approved. They are not measured business impact
and not causal estimates of deploying the policy.
