# Model card: credit-risk PD model with decision policy

| Field | Value |
|---|---|
| Model | Histogram gradient boosting (learning rate 0.05, 15 leaves, 200 iterations, L2 1.0), Platt-calibrated |
| Version | Package 0.2.0; artifact SHA-256 recorded in `models/credit_risk_model.metadata.json` |
| Output | Calibrated probability that a loan ends charged off; approve / review / decline with reason codes |
| Training data | Lending Club issued loans, 2007-06 to 2012-09 (77,187 loans); Zenodo 10.5281/zenodo.11295916 v0.1 |
| Inputs | FICO, debt-to-income, annual income, loan amount, employment length, purpose, housing status |
| Excluded inputs | Interest rate, grade, sub-grade (incumbent outputs); state and ZIP (proxy risk); free text |
| Intended use | Research, teaching and demonstration of leakage-aware credit decisioning |
| Out of scope | Any real credit decision; non-US or current markets; applicants outside the approved-loan population |

## Performance (held-out Oct–Dec 2015)

ROC-AUC 0.647 (95% CI 0.643–0.651), Brier 0.153, ECE 0.028. Mean predicted PD is 0.172 against
an observed 0.199, so PDs are under-predicted because of a rise in the default rate after the
calibration period. Backtest AUC ranges from 0.593 to 0.647 across 2012–2015 origins. Details:
[RESULTS.md](RESULTS.md).

## Decision policy

The per-loan break-even PD comes from assumed lifetime economics (see
[METHODOLOGY.md](METHODOLOGY.md#decision-economics)). A ±0.011 PD review band, sized on
validation, fills 10% review capacity. The policy beats approve-all and a validation-tuned FICO
cut-off in simulation, and beats approve-all in all 27 sensitivity scenarios.

## Ethical and governance considerations

- There are no protected attributes, so fairness on protected groups is unmeasured.
- Geography is excluded as a precaution: it changed 12.4% of decisions with no predictive gain
  (whether it proxies protected characteristics cannot be measured).
- State approval rates still range from 0.70 to 1.0 relative to the highest state.
- Reason codes state the applicant's actual position (above/below typical, or the category);
  they are an aid, not compliant adverse-action notices.

See [GOVERNANCE.md](GOVERNANCE.md).

## Caveats

The training population is approved loans only (selection bias). Outcomes are final
resolution, not fixed horizon. The data have no loan-term field, so maturity and embargo
guarantees hold only for 36-month loans; any 60-month loans in the test window, and their
labels in training, may bias the reported metrics. The economics use flat pricing and are assumptions. The model is not
validated for deployment. See [LIMITATIONS.md](LIMITATIONS.md).

## Maintenance

Retrain when new outcomes mature. Monitor calibration-in-the-large, score PSI and segment
approval rates. The model bundle refuses to load if its SHA-256 differs from the metadata, and
it warns when the installed scikit-learn version differs from the training environment.
