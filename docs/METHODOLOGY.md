# Methodology

## Objective

Estimate, at application time, each applicant's probability of default: the probability that
an issued loan ultimately ends charged off rather than fully paid. Use that estimate to make
an economically justified approve / review / decline decision. The target is the loan's final
resolution, not a fixed-horizon (for example 12-month) PD.

## Features

| Used | Excluded and why |
|---|---|
| `fico_n`, `dti_n`, `revenue` (annual income), `loan_amnt`, `emp_length`, `purpose`, `home_ownership_n` | `int_rate`, `grade`, `sub_grade`: outputs of the incumbent's risk assessment (not in the file; forbidden by config) |
| | `addr_state`, `zip_code`: governance decision, see [GOVERNANCE.md](GOVERNANCE.md) (no validation lift, proxy risk) |
| | `experience_c`: near-constant (25 of 1,347,681 rows differ) |
| | `title`, `desc`: free text, missing for 91% of `desc`, privacy risk |
| | `issue_d`, `id`, `Default`: date, identifier and target |

The configuration rejects any feature on the forbidden list. Preprocessing is fitted inside
each model pipeline on training rows only:
- **Linear models:** winsorizing at the 0.1% and 99.9% training quantiles, `log1p` of income
  and amount, median imputation with missing-value indicators, standardization, and one-hot
  encoding (infrequent categories pooled).
- **Tree models:** native missing-value handling, ordinal encoding of low-cardinality
  categories, and cross-fitted target encoding for any high-cardinality category.

## Data validation

The run stops on a hard failure: missing columns, missing or duplicate IDs, a non-binary or
incomplete target, dates that do not match `%b-%Y`, originations after the configured snapshot,
more than 1% invalid values in any column, or a near-constant model feature (≥ 99.9% one
value). Softer problems are set to missing and counted in `data_quality_report.json`:
placeholder codes (`dti_n = 999`, 38 rows), out-of-range values, unknown categories and
ZIP/state pattern mismatches. Only the 12 required columns are read, with explicit types.

## Outcome maturity (right-censoring)

The curators kept only loans with a final status (fully paid or charged off). For recent
vintages, loans still outstanding at the snapshot are missing, so the loans present are
skewed toward early resolutions. The monthly vintage profile (`vintage_profile.csv`) shows
this directly:

| Issue months | Loans per month | Observed default rate |
|---|---|---|
| 2013-01 to 2015-12 | 6.9k–43k, rising | 0.145–0.21, rising gradually (no break) |
| 2016-03 to 2017-12 | 10k–49k, falling | 0.21–0.27, inflated by early charge-offs |
| 2018-05 to 2018-12 | 1.2k–6.6k | 0.18 falling to 0.01, mostly early prepayments resolved |

The break at about 2016-03 matches a 36-month term window before a snapshot in early 2019.
The system therefore keeps loans issued at least 36 months before the last origination month
in the file (`observation_end = 2018-12`, a conservative lower bound on the snapshot). That
gives loans issued up to 2015-12, with 518,334 later loans excluded.

**What the data can and cannot support.** The snapshot date is not published; it is inferred
from this break, and only its lower bound (2018-12) is certain. The file has **no loan-term
field**, so the 36-month rule is sufficient only for 36-month loans:

- **Test window (2015-10 to 2015-12).** Its 36-month loans had reached their final scheduled
  payment by the snapshot. However, a loan that became delinquent near the end of its term may
  not yet have been charged off. Given the inferred snapshot, any 60-month loans in the window
  had run only about 38–41 months, so they are present only if they had already been charged off or prepaid. The test
  population, and its 19.9% default rate, are therefore not fully eligible for unbiased
  outcome evaluation, and the size of this bias cannot be measured without term data.
- **Development window (to 2012-09).** The embargo guarantees observability at test start only
  for terms up to 36 months. A 60-month loan issued from 2010-11 onwards would not have
  resolved by October 2015. Its label, taken from the later snapshot, is residual future
  information. It affects the target only, not the features.

All features are application-time attributes, so no future information enters the features
themselves.

## Partitions: an as-of deployment design

The test decisions are simulated as if made in October–December 2015. A model deployed then
could only learn from loans whose outcomes were already known. The partitions enforce exactly
that:

| Partition | Months | Rows | Default rate |
|---|---|---|---|
| Train | 2007-06 to 2012-06 | 61,054 | 15.6% |
| Validation | 2012-07 to 2012-09 | 16,133 | 16.5% |
| *Embargo (excluded)* | 2012-10 to 2015-09 | 637,266 | not used |
| Test | 2015-10 to 2015-12 | 114,894 | 19.9% |

- **Test** is the most recent `test_fraction = 15%` of matured rows, cut at a month boundary
  by row share (not by month count, which produced a 46/41/13 split in the original version).
- **Development** data (train + validation) end `label_embargo_months = 36` whole months before
  the test window, so the labels of loans with terms up to 36 months were observable at test
  start (see the term caveat above).
- **Validation** is the most recent 20% of development rows.
- A runtime leakage check verifies disjoint IDs, ordering and the embargo. It records that no
  loan-term field is available, and that the observability guarantee covers terms up to 36
  months. `test_used_for_selection_or_thresholds: false` is a declaration that holds by
  construction (the test partition is passed only to evaluation code), not a computed test.

**Why the embargo matters (measured).** `config/ablation_no_embargo.yaml` runs the identical
pipeline with development data running up to September 2015. Its test ROC-AUC is 0.673 and
its ECE 0.006, against 0.647 and 0.028 with the embargo. Its simulated value is about $209
per application, against $138 (reproduced exactly on the final code). The no-embargo run
trains on 562,392 loans up to 2015-04 instead of 61,054 up to 2012-06, so the gap combines
more data and more recent data. Neither would have been available at decision time under a
final-outcome target, because those loans' outcomes were not yet known. The gap is therefore
the overstatement a leaky design would have produced. The ablation is an evaluation artefact,
never a model to deploy.

## Model selection, calibration and refit

Eight candidates: logistic regression (C ∈ {0.01, 0.1, 1}), histogram gradient boosting
(learning rate ∈ {0.05, 0.1} × leaves ∈ {15, 31}) and a depth-limited random forest. Each is
fitted on train and scored on validation.

The selection metric is the **validation Brier score after cross-fitted Platt recalibration**.
The decision rule needs PDs that are both well ranked and calibratable. Ranking-only metrics
(AUC, AP) ignore calibration, and raw Brier unfairly penalizes models whose scores are merely
mis-scaled. AUC, Gini, KS, AP, log loss, ECE and calibration slope/intercept are all reported.
The test set is never used for selection, tuning, calibration or thresholds.

The selected design is then:
1. calibrated with Platt scaling fitted on the train-model's out-of-time validation scores;
2. refitted on train + validation with the same hyperparameters. The validation-learned
   calibration map is applied to the refitted model. This is similar in spirit to
   scikit-learn's `CalibratedClassifierCV(ensemble=False)`, but uses one out-of-time split
   rather than cross-validation. The mismatch between the train-only scorer and the refitted
   scorer is a known approximation.

Candidates differ only slightly on validation (Brier 0.1309–0.1314; AUC 0.660–0.666). The
gradient-boosting choice is a narrow win, and logistic regression is a defensible, more
interpretable alternative.

## Evaluation

- **Test (once):** discrimination (AUC, Gini, KS, AP), probabilistic accuracy (log loss,
  Brier), calibration (decile table, ECE, slope, intercept), and loan-level bootstrap 95%
  intervals (500 resamples).
- **Stability:** monthly metrics for validation and test, score PSI from validation to test,
  and a **rolling-origin backtest**. At origins 2012-10, 2013-10, 2014-10 and 2015-10 the
  selected design is retrained using only outcomes observable at that origin and evaluated on
  the next three months. The design is fixed in advance; the backtest measures stability and
  chooses nothing.
- **Threshold metrics** are computed at each loan's economic break-even PD. A fixed 0.5 cut-off
  is not used, because no predicted PD reaches it and it has no business meaning.

## Decision economics

For a loan of amount *A* (all parameters are assumptions in `config/default.yaml`):

- Repaid: gain = margin × *A* − operating cost (0.12 × *A* − $100)
- Defaulted: loss = (LGD × EAD − pre-default income) × *A* + operating cost
  ((0.90 × 0.70 − 0.10) × *A* + $100 = 0.53 × *A* + $100)
- Expected value of approval = (1 − PD) × gain − PD × loss
- Break-even PD(*A*) = gain / (gain + loss). The median test-set value is 0.172. Small loans
  have lower break-even PDs because the fixed operating cost weighs more.

Pricing is **flat**: every loan earns the same margin rate, because the incumbent's
risk-based interest rate is excluded. That is why "approve all" shows a large simulated loss
(−$393 per application) even though the incumbent priced risk through interest rates. The
approve-all row is a reference point under these assumptions, not the incumbent's realized
economics.

**Policy.** Approve if PD < break-even − *b*; decline if PD > break-even + *b*; otherwise
send to manual review. The band *b* is set on validation so that about 10% of applicants fall
in it (*b* = 0.011). Capacity is enforced per decision batch: the applicants closest to
break-even are reviewed first, and the overflow falls back to the break-even rule. Reviewer
judgment cannot be observed, so results are reported for three scenarios: reviewers decline
all, reviewers approve all, and perfect reviewers (an upper bound).

**Baselines.** Approve-all (the incumbent's historical approvals); a FICO cut-off chosen on
validation to maximize simulated value (≥ 707); random approval at the model's approval rate;
and perfect foresight (an upper bound).

**Uncertainty and sensitivity.** Paired bootstrap intervals for value per application (model
minus each baseline), and a 27-scenario grid over margin {0.08, 0.12, 0.16} × LGD
{0.75, 0.90, 1.00} × EAD {0.55, 0.70, 0.85}.

## Explanations

- **Global:** permutation importance (AUC drop) of the deployed model on a 20,000-row test
  sample. Logistic regression coefficients and odds ratios are exported when that family is
  selected.
- **Applicant level:** for each feature, the applicant's value is replaced with the training
  median or mode, and the fall in calibrated PD is measured. The top four risk-raising
  features become reason statements. This is model-agnostic and consistent with the deployed,
  calibrated model.
