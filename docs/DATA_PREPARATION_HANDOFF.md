# Data Preparation Handoff

## Completed

- Confirmed that the Landsat files are single June–August 2021–2025 median composites, not annual files.
- Aligned Landsat, Dynamic World, WorldCover, DEM, and GHSL layers on each city's 100 m UTM grid.
- Applied the GHSL urban mask, Landsat observation-count QA, GHSL coverage, and finite-value checks.
- Created 15 physical LST predictors, interpretation layers, exposure fields, and deterministic 1 km spatial block identifiers.
- Produced 38,513 model-ready cells with no duplicate cell IDs and no missing or nonfinite numeric values.
- Exported CSV and Parquet datasets, QA and population summaries, a data dictionary, a model manifest, WorldCover cross-checks, and five EDA figures.
- Added automated tests for alignment, reprojection, quality checks, feature engineering, output round trips, and the valid-hot-cell rule.

## Main Inputs for Modeling

- `outputs/data_preparation/heatshield_model_ready.parquet`
- `outputs/data_preparation/tables/model_manifest.json`
- `outputs/data_preparation/tables/data_dictionary.csv`
- `outputs/data_preparation/tables/qa_city_summary.csv`

## Modeling Rules

- Target: `lst_median_c`
- Use only the predictors listed in `model_manifest.json`.
- Keep `ghsl_population_2020` out of the LST model. It is an exposure layer.
- Group spatial folds by `spatial_block_1km`.
- Use `city` for Leave-One-City-Out evaluation.
- Fit scaling, feature selection, imputation, and hyperparameter tuning only within training folds.

## Remaining Work

The remaining work belongs to the model-exploration stage: baseline comparison, spatial cross-validation, Leave-One-City-Out testing, hyperparameter tuning, final model selection, and explainability. The data-preparation stage does not require separate annual Landsat files unless the project scope changes to year-by-year trend analysis.
