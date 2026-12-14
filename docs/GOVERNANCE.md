# Governance: fairness, proxies and explanations

## What can and cannot be measured

The dataset contains no protected attributes (race, ethnicity, sex, age, marital status,
national origin). Disparate impact on protected groups **cannot be measured** here, and
nothing in this repository establishes fair-lending or regulatory compliance. The checks below
target the most important *proxy* risk that can be examined: geography. In US lending, state
and ZIP-code geography is a well-documented proxy for race and ethnicity.

## Decision: geography excluded from the model

`features.use_geographic: false`. The evidence, all from validation data (the test set played
no part in this decision):

| Variant (selected design, validation 2012-07 to 09) | ROC-AUC | Avg. precision | Brier (recalibrated) |
|---|---|---|---|
| With `addr_state`, `zip_code` | 0.6620 | 0.2677 | 0.1312 |
| Without geography (deployed) | 0.6662 | 0.2722 | 0.1309 |
| Geography only | 0.5165 | 0.1685 | 0.1374 |

Geography adds no predictive value; the model without it is marginally better. Geography
alone is close to uninformative. Yet adding it would change **12.4%** of break-even decisions
on the test window (5.6% of applicants approved only with geography, 6.8% only without). The
geographic features would therefore reshuffle who gets credit without improving risk
prediction. That is the reason they are excluded. Whether those changes track protected
characteristics cannot be measured here, so this is a precautionary decision, not evidence
of a measured proxy effect.
Geographic reason codes are kept in the configuration only so that an analyst who enables the
switch sees them disclosed.

## Remaining geographic disparity

Excluding geography from the model does not remove geographic differences in outcomes,
because income, credit score, loan size and purpose differ by region. On the test window
(states with at least 500 applications, 38 states):

- Approval rates range from 39.0% (NE) to 55.8% (MA); the min-to-max ratio is 0.70.
- 13 states fall below a 0.80 ratio to the highest state: NE, MS, HI, AL, AR, KY, MI, NV, OH,
  IN, TN, MO, SC.
- Observed default rates are generally higher in the lower-approval states (for example NE
  26.2%, AR 26.1%, against MA 18.2%). Lower approval rates partly reflect higher realized risk,
  but this analysis cannot separate legitimate risk differences from proxy effects.

The 0.80 floor echoes the four-fifths rule of thumb, used here as a screening signal only. It
is not a legal test, and states are not protected classes. `test_decisions_by_addr_state.csv`
holds the full table.

## Explanations and reason codes

- **Global drivers** (permutation importance, test sample): credit score (AUC drop 0.076),
  loan amount (0.054), income (0.047), purpose (0.014), debt-to-income (0.007). Employment
  length and housing status contribute little.
- **Reason codes:** each applicant receives up to four risk-raising factors, ranked by how much
  the calibrated PD falls when that factor is set to a typical applicant's value. Each reason
  states the applicant's actual position: above or below the typical applicant for numbers,
  or the category itself. The model is not monotone, and an audit found that fixed wording
  such as "higher than a typical applicant" contradicted the applicant's actual value in up to
  9.7% of debt-to-income citations; the current wording cannot contradict the data. Among test
  applications that were declined or reviewed, the primary reason was:
  - credit score below typical (47.9%);
  - requested amount above typical (32.9%);
  - income below typical (11.9%);
  - a stated loan purpose (5.9% across purposes).
- Reason codes are an explanation aid. They are not a compliant adverse-action notice, which
  would need legal review of the reason wording, the method and its stability.

## Approved-loan selection bias

Every outcome in the data comes from a loan that Lending Club approved. The model is
therefore trained and evaluated on a population already screened by another policy. Its PDs
for applicants that policy would have rejected are extrapolations that cannot be validated
here. Any simulated decline of an approved loan is a statement about that screened population
only. Reject inference, or a controlled experiment, would be required before any claim about
the full applicant population.

## Recommended controls before any real use

1. Fair-lending review with protected-attribute data, or a legally accepted proxy method
   (for example BISG), including disparate-impact testing of decisions.
2. Legal review of adverse-action reason wording and the reason-code method.
3. Ongoing monitoring of calibration-in-the-large, PSI and segment approval rates, with
   recalibration triggers. The backtest shows calibration drifting by −2.1 to +2.8 PD points
   between origins.
4. A documented human-review procedure and reviewer quality measurement. The simulated value
   depends heavily on reviewer behaviour ($115–$261 per application across scenarios).
5. Independent model validation.
