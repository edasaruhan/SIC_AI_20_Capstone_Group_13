# HeatShield Türkiye: Data Preparation and Feature Engineering

## Overview

This stage converts the collected raster layers for Diyarbakır, Şanlıurfa, and Eskişehir into one reproducible 100 m modeling table. The result contains 38,513 quality-controlled urban grid cells. Land surface temperature is the model target, physical environmental variables are retained as predictors, and residential population is kept only for later exposure and priority analysis. No scaling or feature selection is applied before model validation, since those operations must be fitted within each training fold.

## Data Collection

The analysis uses the GeoTIFF files already stored in the project repository. Separate annual Landsat files are not required because the project estimates typical summer surface heat rather than an annual trend. The supplied Google Earth Engine workflow pools valid June through August observations from Landsat 8 for 2021–2025 and Landsat 9 for 2022–2025, then calculates a single five-year median composite for each study city.

The Landsat export contains median land surface temperature in Kelvin and Celsius, its standard deviation, valid-observation count, a QA validity flag, median NDVI, median NDBI, and Liang broadband albedo. Cloud, shadow, snow, cirrus, dilated-cloud, saturation, and thermal-uncertainty filters are applied before compositing. A cell is marked valid when at least five observations remain.

Dynamic World provides land-cover probabilities, ESA WorldCover is retained as an independent land-cover cross-check, Copernicus DEM supplies elevation and slope, and GHSL supplies settlement class, built surface, built height, and 2020 population. All layers are aligned to the Landsat grid in each city's UTM coordinate reference system: EPSG:32637 for Diyarbakır and Şanlıurfa, and EPSG:32636 for Eskişehir.

## Data Cleaning and Quality Assurance

The preparation pipeline checks CRS, raster dimensions, affine transforms, band names, numeric validity, and source consistency before joining the layers. It verifies that the Celsius and Kelvin LST bands differ by 273.15 K within the small tolerance needed for exported raster precision. It also checks that the Landsat QA flag matches the five-observation rule, Dynamic World probabilities sum to one, and NDVI and NDBI remain within the valid interval from -1 to 1.

The urban study area is defined with GHSL Degree of Urbanisation classes 21 and above. Cells are retained only when they are urban, pass the Landsat QA rule, have GHSL coverage, and contain finite values for the target and all model predictors. Statistical extremes are not removed automatically because unusually hot cells are part of the phenomenon being modeled.

| City | Urban cells | Passed Landsat QA | Model-ready cells | Retained rate |
| --- | ---: | ---: | ---: | ---: |
| Diyarbakır | 14,330 | 14,310 | 14,307 | 99.84% |
| Şanlıurfa | 10,147 | 10,144 | 10,144 | 99.97% |
| Eskişehir | 14,076 | 14,062 | 14,062 | 99.90% |
| **Total** | **38,553** | **38,516** | **38,513** | **99.90%** |

The final table contains no duplicate cell identifiers and no missing or nonfinite numeric values. Area-weighted population aggregation gives 2,249,486.71 people in the urban mask before QA and 2,248,245.62 people in the model-ready cells. The small difference represents cells removed by the QA and coverage rules. These values are aggregation checks, not new population estimates.

## Exploratory Data Analysis

Median summer LST differs clearly across the three cities. Diyarbakır has the highest mean and median, followed by Şanlıurfa and Eskişehir. The full ranges are retained because they are spatially valid observations rather than automatically defined errors.

| City | Cells | Mean LST (°C) | Median LST (°C) | Standard deviation (°C) | Minimum (°C) | Maximum (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Diyarbakır | 14,307 | 50.085 | 50.269 | 3.566 | 32.133 | 61.680 |
| Şanlıurfa | 10,144 | 48.593 | 48.325 | 3.116 | 37.477 | 58.389 |
| Eskişehir | 14,062 | 43.738 | 43.883 | 2.654 | 31.687 | 55.546 |

Across the pooled dataset, NDVI has a negative correlation with LST (r = -0.533), while NDBI (r = 0.412) and bare-ground probability (r = 0.445) have positive correlations. These values are descriptive and may partly reflect differences between cities. They are not interpreted as causal effects, and model performance will be evaluated with spatial cross-validation and Leave-One-City-Out tests.

WorldCover is not used as a second set of model predictors. It is used to check whether the Dynamic World fractions show broadly consistent spatial patterns. Agreement is strongest for water (r = 0.860), cropland (r = 0.807), and built land (r = 0.767) in the pooled model-ready data. Lower agreement for grass, shrub, and bare ground indicates classification differences that should remain visible in the limitations rather than being hidden through manual replacement.

## Feature Engineering

The model target is `lst_median_c`. The predictor set contains median NDVI, median NDBI, Liang albedo, eight Dynamic World fractions, GHSL built-surface fraction, GHSL built height, elevation, and slope. Snow and ice is used as the omitted Dynamic World reference class to avoid perfect compositional redundancy.

GHSL built surface is converted from square meters per cell to a bounded fraction of the 100 m cell. Built height is calculated as a built-surface-weighted mean during reprojection. The pipeline also derives total vegetation probability and vegetation deficit for interpretation, but these derived summaries are not added to the current predictor set because they duplicate information already present in the individual land-cover fractions.

Population, city, coordinates, cell identifiers, observation counts, QA fields, and WorldCover cross-check columns are excluded from the LST predictor set. Population is an exposure layer rather than a physical predictor. Each record also receives a stable `spatial_block_1km` value for grouped spatial validation. The dataset contains 216 blocks in Diyarbakır, 143 in Şanlıurfa, and 205 in Eskişehir.

## Data Transformation and Implementation

All rasters are transformed to the city's snapped 100 m Landsat grid. Continuous aligned layers are read directly. GHSL population and built-surface totals are reprojected with sum resampling so that source-cell quantities are distributed across overlapping target cells. Built height is aggregated with built surface as the weight. GHSL settlement class is reprojected with nearest-neighbor resampling before the urban mask is created.

The final data is written in CSV and Parquet formats. The CSV supports inspection and common analysis tools, while Parquet preserves data types and loads faster for model development. The delivery also includes a data dictionary, model manifest, city-level QA table, population aggregation summary, feature summary, missing-value report, WorldCover cross-check, and five EDA figures. The original GEE reference code and the local preparation script are stored with the project so the process can be rerun from the raw files.

## Model Development Handoff

The model developer can use `heatshield_model_ready.parquet` as the primary input. `lst_median_c` is the target and the exact predictor list is stored in `model_manifest.json`. Spatial folds should group records by `spatial_block_1km`, and city transferability should be tested by holding out one city at a time. Any scaler, feature selector, imputer, or hyperparameter search must be fitted inside the training portion of each fold. The model-ready table itself should remain unscaled.

## Interpretation Limits

The target represents typical clear-sky daytime land surface temperature for summer 2021–2025. It is not air temperature, a daily heat index, or a year-by-year trend. The supporting datasets also use different reference years, including 2020 GHSL population and 2018 GHSL built height. For these reasons, the output supports comparative spatial analysis and planning within the stated scope, but it should not be described as a clinical health-risk estimate or a current census count.
