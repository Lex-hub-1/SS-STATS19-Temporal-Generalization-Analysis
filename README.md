# STATS19 Supplementary Validation

Supplementary reproducibility package for **"What factors are associated with
severe E-Scooter crashes? A machine learning approach with SHAP
explainability"**.

## Scope

The paper's Mendeley Version 1 dataset has no calendar year or collision
identifier. This package reconstructs a separate casualty-level dataset from
the official STATS19 collision, vehicle, and casualty tables for two checks:

1. a calendar-year temporal hold-out (train 2020--2022, test 2023--2024); and
2. collision-grouped evaluation using the true `collision_index`.

This is a separately reconstructed raw-STATS19 sensitivity dataset, not a
replacement for the 5,166-row Mendeley dataset used in the paper.

## Dataset Construction

The builder enforces one row per unique (`collision_index`, `casualty_reference`)
and links each casualty to its referenced e-scooter when possible; it otherwise
uses the sole, or lowest-numbered, e-scooter in the collision.  Each collision's
output row count equals `NumCasualties`.  The final dataset contains 6,121
casualties across 5,752 collisions (341 multi-casualty, 710 records).

Raw-to-analysis fields are defined from the source STATS19 tables as follows:

- Exactly linked e-scooter drivers/passengers are assigned `TypeVehCasualty=90`.
- `SiteCondition` is sourced from `special_conditions_at_site`.
- `PedCrossFacilities` uses the physical-facility field with a documented 2024 crosswalk.

SHAP Spearman correlations align all 25 feature ranks by feature name before
calculation.  The complete field mapping and per-field missing rules are in
[`FIELD_MAPPING.md`](FIELD_MAPPING.md).

## Data and Preprocessing

- Source: Department for Transport STATS19 tables, 2020--2024.
- Coverage: 1 January 2020 through 30 November 2024.
- Unit: one casualty in an e-scooter-involved collision.
- Records: 6,121 casualties across 5,752 collisions.
- Target: serious/fatal (`Class=0`) versus slight (`Class=1`).
- Features: the same 25-variable schema used by the paper.
- Missing sentinels are defined field by field; the builder does not apply a
  global `[-1, 99]` replacement. Imputation and continuous-feature scaling are
  fitted on each training partition only.
- Imbalance: SMOTENC is fitted on each training partition only. After
  resampling, nominal predictors are restored to pandas categorical dtype and
  supplied to LightGBM as native categorical features, with train-defined
  category domains reused at prediction time.
- Model: LightGBM with the paper's fixed tuned hyperparameters.
- `TypeVehCasualty` contains 4,802 e-scooter occupants (code 90), 912
  pedestrians (code 0), and 407 occupants of other vehicle types.

## Temporal Validation

The chronological model trains on 2020--2022 and is tested only on 2023--2024.
The benchmark comprises 20 collision-group-aware random splits with
approximately the same train/test fraction as the temporal split. Neither side
contains collision overlap, and the training sizes are comparable.

| Metric | Temporal test, 2023--2024 | Group-aware random benchmark, mean +/- SD |
|---|---:|---:|
| Weighted F1 | 0.642 | 0.640 +/- 0.009 |
| AUC-ROC | 0.601 | 0.608 +/- 0.007 |
| Serious/fatal-class recall | 0.377 | 0.414 +/- 0.019 |
| Serious/fatal-class average precision | 0.380 | not aggregated |

The temporal split contains 3,420 training and 2,701 test casualties, with zero
collision overlap. Performance is close to the matched random benchmark, but
the difference is descriptive and is not treated as a causal estimate of
temporal drift.

SHAP is computed for all 20 group-aware random benchmarks. Against the temporal
ranking, full-rank Spearman rho is 0.847 +/-
0.057 across those runs (range 0.717--0.937), and top-five overlap is 3.75 +/-
0.44 (3--4 features). Across all 190 pairs of random benchmarks, rho is 0.851
+/- 0.050 and top-five overlap is 4.01 +/- 0.55. ImpactPoint,
PedCrossFacilities, and RiderAge appear in the top five in all 20 runs. The
feature-wise mean random ranking and temporal ranking overlap in 4 of 5 top
features, with rho = 0.899 (`p=1.09e-9`). ImpactPoint ranks first in both.
NumVehicles does **not** rank first in this raw-STATS19 analysis. The
package therefore supports moderate within-dataset ranking stability but does
not independently confirm the Mendeley model's complete SHAP ranking.

A descriptive result does remain directionally consistent across periods:
single-vehicle casualties have a higher serious/fatal rate than two-vehicle
casualties in both 2020--2022 (35.4% versus 25.2%) and 2023--2024 (38.4% versus
26.2%). This is an association, not a causal effect.

## Collision-Level Validation

There are 341 multi-casualty collisions covering 710 casualties (11.6% of the
dataset). The row-random baseline contains measured leakage: 108 collision IDs
appear in both train and test, affecting 113 of 1,225 test rows. Every grouped
fold has exactly zero collision overlap.

| Metric | Row-random split | Grouped split | Grouped 5-fold mean +/- SD |
|---|---:|---:|---:|
| Weighted F1 | 0.634 | 0.643 | 0.640 +/- 0.008 |
| AUC-ROC | 0.610 | 0.619 | 0.614 +/- 0.009 |
| Serious/fatal-class recall | 0.406 | 0.400 | 0.421 +/- 0.017 |

The grouped and row-random point estimates are similar in this experiment, but
they are based on different test observations. The results are therefore not
presented as proof that collision leakage has no effect. They show that the
reported grouped estimates are not inflated by train/test collision overlap.

The grouped and row-random SHAP top-five sets overlap in 3 of 5 features, with
feature-aligned full-rank Spearman rho = 0.762 (`p=9.47e-6`).

## Repository Structure

```text
data/stats19_escooter_temporal.csv
data/raw_stats19_manifest.json
FIELD_MAPPING.md
DATA_LICENSE.md
LICENSE
scripts/download_stats19.py
scripts/build_dataset.py
scripts/validation_common.py
scripts/temporal_validation.py
scripts/collision_level_validation.py
scripts/audit_results.py
results/temporal_validation_results.json
results/collision_level_results.json
results/dataset_build_audit.json
figures/*.png
```

## Reproduction

Run all commands from the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/download_stats19.py
python3 scripts/build_dataset.py
python3 scripts/temporal_validation.py
python3 scripts/collision_level_validation.py
python3 scripts/audit_results.py
```

The raw downloads are ignored by Git because they can be recreated from the
official source. Their URLs, byte sizes, retrieval date, and SHA-256 digests
are recorded in `data/raw_stats19_manifest.json`. The generated CSV is
versioned; the two model-result JSON files include its SHA-256 digest and the
analysis package versions. `audit_results.py` recomputes
the three critical mappings from the official raw tables and checks field
domains, per-field sentinels, casualty uniqueness, collision disjointness,
selected confusion-matrix arithmetic, the generated analysis-CSV hash,
top-five ordering, feature-aligned Spearman calculations, and invariants of all
20 archived random-benchmark SHAP results. This is an archived-output invariant
audit rather than an independent refit of all models.

## Interpretation Limits

- The raw extraction and the Mendeley file use different preprocessing and
  contain different records. In particular, this collision-wide sensitivity
  dataset retains occupants of non-e-scooter vehicles, so `TypeVehCasualty` is
  not restricted to the main dataset's codes 0 and 90. SHAP rankings need not
  be identical.
- The random temporal benchmark is size- and group-matched, but temporal versus
  random differences remain descriptive.
- In 2024, 693 of 1,314 records lack `special_conditions_at_site`; no
  semantically different carriageway-hazard field is substituted. The physical
  crossing crosswalk recovers explicit consolidated categories, but current
  human-control codes 11/12 cannot identify a physical facility; 37 of 1,314
  2024 records remain missing for `PedCrossFacilities`.
- STATS19 does not contain helmet use, intoxication, travel speed, or rider
  experience, so predictive performance and causal interpretation are limited.
- A non-e-scooter casualty in a collision with more than one e-scooter may not
  have a unique e-scooter rider linkage. The builder uses a documented,
  deterministic fallback rather than duplicating the casualty.

## License

- STATS19 data: Open Government Licence v3.0 (Crown copyright); see
  [`DATA_LICENSE.md`](DATA_LICENSE.md).
- Code: MIT; see [`LICENSE`](LICENSE).
