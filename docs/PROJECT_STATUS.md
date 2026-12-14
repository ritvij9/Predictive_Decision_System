# Project status

**Version 0.2.0: research and demonstration quality. Not validated for lending decisions.**

| Area | Status |
|---|---|
| Data acquisition and integrity | Done: pinned SHA-256, verified download and re-verification on every run |
| Data validation | Done: strict contract and quality rules with a JSON report |
| Leakage controls | Done: outcome-maturity filter, 36-month label embargo, runtime leakage checks, leakage ablation |
| Modelling | Done: three model families with tuning, validation-only selection, Platt calibration, refit |
| Evaluation | Done: test metrics with bootstrap intervals, monthly stability, PSI, rolling-origin backtest |
| Decision policy | Done: exposure-based economics, approve/review/decline with capacity, baselines, sensitivity |
| Governance | Done: geographic ablation and decision-flip analysis, state disparity, reason codes, model card |
| Engineering | Done: typed strict configuration, CLI (download/validate/train/score/demo), model bundle with metadata, locked dependencies, 85% coverage gate |
| Verified installs | Windows only: Python 3.11–3.14 (lock files) and 3.11 at lowest declared versions. Linux and macOS not executed; the CI workflow is defined but has never run. |
| Empirical results | Produced on the verified dataset; see [RESULTS.md](RESULTS.md) |

## Open items before any real-world use

- Fair-lending analysis with protected-attribute data or an accepted proxy method.
- Independent model validation and legal review of reason codes.
- Production monitoring (calibration, PSI, segment approval rates) with recalibration rules.
- A loan-term field, or fixed-horizon outcomes, to remove residual censoring and label
  observability gaps for 60-month loans.
- Execution of the CI workflow (Linux, macOS).
- Reject inference, or experimental data, to address approved-loan selection bias.
