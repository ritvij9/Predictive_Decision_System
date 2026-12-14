# Predictive Decision System

A reproducible credit-risk modelling and lending-decision system built on the public Lending
Club loan-granting dataset. It estimates each applicant's probability of default (PD) from
application-time information, converts the PD into an exposure-based expected value, and makes
an **approve / review / decline** decision under an explicit manual-review capacity, with
applicant-level reason codes.

> **Scope.** This is an offline research and demonstration system, not a validated lending
> product. The data contain only loans the incumbent lender approved, so outcomes for rejected
> applicants are unknown. Every dollar figure is an **assumption-based simulation** on
> historical outcomes, not measured business impact and not a causal estimate. Do not use it
> to make real credit decisions. See [limitations](docs/LIMITATIONS.md).

## Headline results (real data, held-out test window Oct–Dec 2015)

| | Value |
|---|---|
| Dataset | 1,347,681 loans, SHA-256 `207d65b2…5acc` verified |
| Selected model | Histogram gradient boosting, Platt-calibrated (chosen on validation only) |
| Test ROC-AUC (95% CI) | 0.647 (0.643–0.651) |
| Test Brier score / ECE | 0.153 / 0.028 |
| Test decisions (approve / review / decline policy) | 47.9% approve, 9.5% review, 42.6% decline |
| Simulated value per application, break-even policy vs FICO ≥ 707 cut-off (tuned on validation) | +$27 (95% CI +$14 to +$40) |
| Simulated value per application, break-even policy vs approving every loan | +$530 (95% CI +$509 to +$551) |

How to read these numbers:
- **The dollar figures are simulations, not measured outcomes.** They apply assumed economics
  (12% margin, flat pricing) to the historical outcomes of loans the incumbent approved.
- **The FICO comparison is the meaningful baseline.** The approve-all comparison is large
  mainly because flat pricing makes approving every loan unprofitable by construction.
- **The value rows use the automatic break-even rule** (no manual review); the decision row
  uses the full approve/review/decline policy.
- **The data have no loan-term field.** Maturity and embargo guarantees hold for 36-month
  loans; any 60-month loans remain partly censored (see
  [limitations](docs/LIMITATIONS.md)).

Full numbers, caveats and how to reproduce them are in [docs/RESULTS.md](docs/RESULTS.md).

## Quick start

Supported Python: **3.11–3.14**. The lock files pin exact versions that have prebuilt wheels
for Windows, Linux and macOS. Verified so far by clean installs on **Windows only**: Python
3.11, 3.12, 3.13 and 3.14 with the lock files, and Python 3.11 at the lowest declared versions.
The CI workflow defines Linux and macOS jobs, but it has not yet been executed.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv            # or: python -m venv .venv (any Python 3.11-3.14)
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .
python -m pytest
python -m ruff check .
```

**Linux / macOS**

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pip install --no-deps -e .
python -m pytest && python -m ruff check .
```

Runtime-only installs use `requirements.txt` instead of `requirements-dev.txt`.

### Offline demonstration (no download, a few seconds)

```bash
credit-decisions demo
```

This generates **synthetic** loans, trains and evaluates the full system, and scores 12
synthetic applicants with decisions and reason codes. Synthetic results have no empirical
meaning.

### Real data

```bash
credit-decisions download      # ~168 MB from Zenodo; SHA-256 verified against the config
credit-decisions validate      # data-quality report (strict: fails on contract violations)
credit-decisions train         # about 1 minute; reports -> reports/generated, model -> models/
credit-decisions score --input examples/sample_applicants.csv --output decisions.csv
```

Running `python -m credit_decisions.cli` with no subcommand still trains, and
`--download-only` still works, as in earlier versions. Any configuration value can be
overridden for a run, for example `--set split.label_embargo_months=0`.

## How it works

1. **Acquisition and integrity.** Downloads the versioned Zenodo file atomically with retries
   and refuses to continue if its SHA-256 differs from the pinned value.
2. **Strict validation.** Unique IDs, binary target, dates parsed with an explicit format,
   value ranges, placeholder codes (`dti_n = 999`), allowed categories and ZIP/state patterns.
   It fails above a 1% invalid-value tolerance or on near-constant features. Only the
   required columns are read.
3. **Outcome maturity.** Loans issued within 36 months of the data snapshot are excluded,
   because only their early resolutions are present (right-censoring; see the
   [vintage evidence](docs/METHODOLOGY.md#outcome-maturity-right-censoring)).
4. **As-of partitions.** The test window is the most recent 15% of matured loans. Development
   data end 36 whole months before it, so training, selection and calibration labels of
   loans with terms up to 36 months were observable when the test decisions would have been
   made. The source has no loan-term field, so this cannot be guaranteed for 60-month loans.
   Validation is the most recent 20% of development rows. Partitions are cut by row share,
   keeping whole months together.
5. **Models.** Regularized logistic regression, histogram gradient boosting and random forest
   over small hyperparameter grids. Selection uses the validation Brier score after
   cross-fitted recalibration. The winner is calibrated on validation and refitted on all
   development data.
6. **Evaluation.** Test-set discrimination and calibration with bootstrap intervals, monthly
   stability, PSI, and a rolling-origin backtest across 2012–2015.
7. **Decisions.** Per-loan break-even PD from exposure, margin, loss-given-default,
   exposure-at-default, pre-default income and operating cost. A review band around break-even
   is sized on validation to fill review capacity. The policy is compared with approve-all, a
   FICO cut-off tuned on validation, random approval and a perfect-foresight bound, with
   sensitivity and bootstrap analysis.
8. **Governance and explanations.** Geographic ablation and decision-flip analysis, approval
   disparity by state, permutation importance, and counterfactual reason codes.
9. **Persistence.** A model bundle with a metadata file (data and config fingerprints,
   environment, policy, model SHA-256), checked on load.

## Outputs

`credit-decisions train` writes the model bundle to `models/` and these reports to
`reports/generated/`:

| File | Content |
|---|---|
| `report.md`, `run_summary.json` | Human-readable report and complete machine-readable record of the run |
| `data_quality_report.json`, `vintage_profile.csv` | Validation results; loans and default rate by origination month |
| `partition_summary.csv` | Partition sizes, months and default rates |
| `validation_model_comparison.csv`, `validation_threshold_sweep.csv` | Model selection and threshold analysis (validation only) |
| `test_metrics.csv`, `test_metric_confidence_intervals.csv`, `test_calibration.csv` | Held-out performance |
| `performance_by_period.csv`, `rolling_origin_backtest.csv` | Stability over time |
| `test_policy_comparison.csv`, `test_policy_bootstrap.csv`, `test_sensitivity_analysis.csv` | Decision simulation |
| `geographic_ablation.csv`, `test_decisions_by_addr_state.csv` | Governance diagnostics |
| `test_permutation_importance.csv`, `test_primary_reason_frequency.csv` | Explanations |

Generated files, models and data are excluded from version control. Review privacy, licensing
and governance requirements before sharing any of them.

## Repository layout

```text
config/                 default.yaml (production), demo.yaml, ablation_no_embargo.yaml
data/                   raw/ and processed/ (contents ignored)
docs/                   Methodology, results, governance, model card, provenance, limitations
examples/               Synthetic applicant file for the scoring command
src/credit_decisions/   Package: data, features, modeling, decision, explain, governance,
                        backtest, artifacts, scoring, pipeline, reporting, cli, synthetic
tests/                  Unit and integration tests (coverage gate: 85%)
models/                 Locally generated model bundles (ignored)
reports/generated/      Locally generated reports (ignored)
.github/workflows/      CI: lint, OS x Python matrix, lowest-version check, packaging
```

## Reproducibility

- The dataset is pinned by Zenodo record, version and SHA-256, and verified on every run.
- Dependencies are locked (`requirements*.txt`, generated by `uv pip compile --universal`).
  Clean installs and the full test suite were run on Windows with Python 3.11–3.14, and on
  Python 3.11 at the lowest versions allowed by `pyproject.toml`. The CI workflow
  (Ubuntu, Windows, macOS) is defined but has not yet been run.
- Each run records its configuration fingerprint, data digest, package versions, platform and
  timestamps. The model metadata records the model file's SHA-256.
- Seeds are fixed. A test checks that repeated runs agree to floating-point tolerance, and
  two full real-data runs produced identical metrics, policy values and bootstrap intervals.

Documentation: [methodology](docs/METHODOLOGY.md) · [results](docs/RESULTS.md) ·
[governance](docs/GOVERNANCE.md) · [model card](docs/MODEL_CARD.md) ·
[data provenance](docs/DATA_PROVENANCE.md) · [limitations](docs/LIMITATIONS.md)
