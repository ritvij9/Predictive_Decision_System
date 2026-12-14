# Data provenance

| Field | Value |
|---|---|
| Dataset | Lending Club loan dataset for granting models |
| Repository | https://zenodo.org/records/11295916 |
| DOI | https://doi.org/10.5281/zenodo.11295916 |
| Version | 0.1 (published 27 May 2024, Universidad Complutense de Madrid) |
| License (as reported by the repository) | CC BY 4.0 |
| File | `LC_loans_granting_model_dataset.csv` |
| Size (verified) | 167,468,415 bytes |
| SHA-256 (verified 2026-12-14) | `207d65b2712f775a91404496ab27c786ac0da6b0f977f849e6d5d8149e925acc` |
| Rows / columns (verified) | 1,347,681 / 15 |

Columns: `id, issue_d, revenue, dti_n, loan_amnt, fico_n, experience_c, emp_length, purpose,
home_ownership_n, addr_state, zip_code, Default, title, desc`. Origination dates are month-year
text (for example `Dec-2015`) covering 2007-06 to 2018-12. The target `Default` is 1 for
charged-off and 0 for fully paid loans (19.98% positive).

The curators derived the file from Lending Club issued loans from 2007–2018. They kept
explanatory variables described as available at application time, removed loans in transitional
states (so only resolved loans remain), and excluded the lender-generated interest rate, grade
and sub-grade.

## Integrity in this repository

- The expected digest is pinned in `config/default.yaml` (`data.expected_sha256`).
- `credit-decisions download` streams the file, hashes it during the download, and only moves
  it into place if the digest matches. An existing file is verified, never overwritten
  silently.
- Every training run re-verifies the digest and records it in `run_summary.json` and in the
  model metadata.

## Observed data characteristics

- No duplicate IDs; no missing target values or dates.
- `dti_n` uses `999` as a placeholder in 38 rows (treated as missing). 1,680 rows have DTI
  between 60 and 998 and are kept, but winsorized in linear models.
- `experience_c` equals 1 in all but 25 rows and is excluded as near-constant.
- `emp_length` uses `NI` ("not informed"), which is kept as its own category.
- `desc` is missing for 91% of rows and is absent for every loan issued from 2015 onwards.
- Default rates and volumes by vintage show right-censoring after about 2016-03. See
  [METHODOLOGY.md](METHODOLOGY.md#outcome-maturity-right-censoring).

The raw file is not redistributed by this repository. Verify the source record and license
before any use or redistribution.

Source description: https://produccioncientifica.ucm.es/documentos/668fc499b9e7c03b01be2366?lang=en
