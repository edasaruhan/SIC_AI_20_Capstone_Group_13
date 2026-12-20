# HeatShield Türkiye

**An Explainable Urban Heat Analysis and Cooling Priority Web Application**  
*Samsung Innovation Campus — Group 13*

---

## Overview

Extreme summer heat affects urban neighborhoods unevenly depending on vegetation cover, impervious surfaces, bare ground, elevation, and residential density. **HeatShield Türkiye** is a planned bilingual (**Turkish / English**) geospatial web application designed to model daytime land surface temperature (LST) from physical environmental features, explain spatial heat patterns, test cross-city model transferability, and support neighborhood-scale cooling prioritization.

### Study Cities
- **Diyarbakır (`EPSG:32637`):** Main semi-arid pilot city for core pipeline development.
- **Şanlıurfa (`EPSG:32637`):** Regional semi-arid comparison city with similar hot summer conditions.
- **Eskişehir (`EPSG:32636`):** Higher-elevation continental plateau comparison city to test cross-climate transferability.

> **Scope & Interpretation Note:** Results will represent typical clear-sky daytime surface heat and residential exposure rather than clinical health risk, air temperature, or daily weather. Priority scores will be interpreted within each city, and three pilot cities are not intended to claim nationwide generalization across Türkiye.
---

## Alignment with Sustainable Development Goals (SDGs)

- **SDG 11 — Sustainable Cities and Communities:** Supports local neighborhood-scale planning for extreme summer heat.
- **SDG 13 — Climate Action:** Supports data-informed urban adaptation to rising temperatures.
- **SDG 10 — Reduced Inequalities:** Pairs residential heat exposure with published provincial demographic context without inferring neighborhood-level social vulnerability from province averages.

---

## Data Sources and Processing

The modeling table combines multi-source raster layers on snapped 100 m UTM grids. The data-preparation outputs are provided as CSV and Parquet files under `outputs/data_preparation/`.

| Dataset | Source | Coverage / Epoch | Format | Role |
|---|---|---|---|---|
| **Landsat 8 & 9 Collection 2 Level-2** | USGS (via Google Earth Engine) | June–August 2021–2025 | `GeoTIFF` | Five-year median composite of valid summer observations for LST, NDVI, NDBI, and albedo, with observation-count and QA layers |
| **Dynamic World V1 & ESA WorldCover** | Google / ESA (via GEE) | Summer 2021–2025 (`DW`); 2021 (`WorldCover`) | `GeoTIFF` | 10 m land-cover probability fractions aggregated to 100 m cells (`WorldCover` retained for external cross-checking) |
| **Copernicus DEM GLO-30** | ESA / Copernicus | Static 30 m DEM | `GeoTIFF` | Terrain elevation and slope controls |
| **GHSL P2023A (`SMOD`, `BUILT_S`, `POP`, `BUILT_H`)** | European Commission JRC | 2020 (`BUILT_H`: 2018) | `GeoTIFF` (`ESRI:54009`) | Urban study boundaries, built-up surface/height features, and area-weighted residential population exposure |
| **OpenStreetMap Turkey Extract** | OpenStreetMap / Geofabrik | Snapshot (`~654 MB`) | `PBF` *(external link)* | Supplementary green space, water, and road network context |
| **2025 Demographic Tables** | TurkStat (`TÜİK` ADNKS) | 2025 | `CSV` / `XLS` | Provincial and district demographic context retained strictly at its published administrative scale |

> **Note on OpenStreetMap PBF Size:** Because the raw Geofabrik Turkey extract (`turkey-latest.osm.pbf`, ~654 MB) exceeds GitHub's 100 MB per-file limit, it is not tracked directly in Git; download instructions are provided in `data/raw/osm/README.md` (`https://download.geofabrik.de/europe/turkey.html`).

---

## Data Preparation and Model Exploration

1. **Preprocessing and leakage prevention:** Cloud, shadow, cirrus, snow, radiometric-saturation, and thermal-uncertainty filtering are applied before export. All layers are aligned to city-specific 100 m UTM grids. Population is retained only for the later exposure layer and is not used to predict LST.
2. **Modeling table:** The final table contains **38,513 quality-controlled urban grid cells**, the LST target (`lst_median_c`), and **15 physical environmental predictors**. It contains no duplicate cell identifiers, missing predictor values, or non-finite numeric values.
3. **Spatial validation:** Six regressors are compared using identical 5-fold `GroupKFold` splits based on 564 deterministic 1 km spatial blocks. Scaling and hyperparameter selection are performed inside the training folds. A 2 km block-size sensitivity analysis and three-fold **Leave-One-City-Out (LOCO)** evaluation are also reported.
4. **Selected model:** **XGBoost** is selected as the primary model based on spatial-CV accuracy, runtime, same-climate transfer, and verified TreeSHAP support. HistGBM remains a close scikit-learn alternative.

### Model Exploration Results

| Model | 1 km Spatial CV R² | MAE (°C) | RMSE (°C) | 2 km RMSE (°C) |
|---|---:|---:|---:|---:|
| **XGBoost** | **0.9004** | **1.012** | **1.332** | 1.429 |
| HistGBM | 0.8975 | 1.025 | 1.351 | 1.434 |
| CatBoost | 0.8974 | 1.030 | 1.351 | **1.428** |
| Random Forest | 0.8880 | 1.072 | 1.412 | 1.474 |
| Ridge Regression | 0.7046 | 1.816 | 2.293 | 2.327 |
| Linear Regression | 0.7046 | 1.816 | 2.293 | 2.326 |

LOCO results show useful transfer between the two semi-arid cities. Transfer to Eskişehir has a strong macro-climate baseline shift, so absolute cross-city predictions are not interpreted as reliable without calibration. Bias-adjusted errors and rank correlations are reported to separate within-city spatial pattern transfer from the city-level temperature offset.

TreeSHAP groups topography, spectral indices, vegetation cover, and built morphology as the dominant modeled driver families. These are model associations and should not be interpreted as causal effects.

---

## Reproducible Data Preparation

The data-preparation stage uses the supplied 2021–2025 five-year summer composites directly. Separate annual files are not required because the study target is typical summer surface heat rather than a year-to-year trend. The pipeline aligns all layers to each city's 100 m Landsat grid, applies the GHSL urban mask and Landsat QA rule, derives interpretable features, and writes model-ready CSV and Parquet files together with QA tables and EDA figures.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-data-preparation.txt
.venv/bin/python scripts/run_data_preparation.py
.venv/bin/pytest -q tests/test_data_preparation.py
```

The output keeps physical values in their original units. Any scaling or feature selection must be fitted only on training folds during model development. The `spatial_block_1km` field is a grouping key for spatial cross-validation, while `city` supports Leave-One-City-Out evaluation. Population is retained as an exposure variable and is not included among the LST predictors.

## Repository Status

- **Included:** reproducible data-preparation pipeline, unit tests, model-ready CSV/Parquet files, QA tables, EDA figures, and the combined data-preparation/model-exploration report.
- **Documented in the final report:** model selection, spatial CV, LOCO evaluation, residual diagnostics, and TreeSHAP findings.
- **Pending model-code handoff:** the model-exploration implementation and its generated artifacts will be added after the modeling code is shared by its author. The results above are therefore report-backed but are not yet independently rerunnable from this repository.

## Repository Structure

```text
HeatShield-Turkiye/
├── README.md
├── requirements.txt
├── requirements-data-preparation.txt
├── pytest.ini
├── .gitignore
├── scripts/
│   ├── gee_landsat_reference.py
│   └── run_data_preparation.py
├── src/heatshield_data/
│   ├── pipeline.py
│   └── reporting.py
├── tests/
│   └── test_data_preparation.py
├── outputs/data_preparation/
│   ├── heatshield_model_ready.csv
│   ├── heatshield_model_ready.parquet
│   ├── figures/
│   └── tables/
├── docs/
│   ├── HeatShield_Turkiye_Data_Prep_and_Model_Exploration_Final.pdf
│   ├── HeatShield_Turkiye_Data_Preparation_Feature_Engineering.md
│   ├── DATA_PREPARATION_HANDOFF.md
│   ├── HeatShield_Turkiye_Group13_Idea_Proposal.pdf
│   └── HeatShield_Turkiye_Literature_Data_Technology_Submission1.pdf
└── data/
    └── raw/
        ├── landsat/          # Multi-year summer Landsat 8/9 C2 L2 rasters (GeoTIFF)
        ├── dynamic_world/    # 10 m Dynamic World summer probabilities & WorldCover (GeoTIFF)
        ├── dem/              # Copernicus GLO-30 elevation rasters (GeoTIFF)
        ├── ghsl/             # JRC GHSL P2023A native settlement, built-up & population clips
        ├── tuik/             # Official 2025 TÜİK provincial & district demographic tables (CSV/XLS)
        └── osm/              # Geofabrik Turkey OSM PBF download instructions
```

---

## Key References

1. Saraçoğlu, A. (2026). *Reassessing Urban Heat Island Intensity Using Vegetation-Based References in a Semi-Arid City: The Case of Diyarbakır.* International Journal of Engineering and Geosciences, 11(3), 722–731. https://doi.org/10.26833/ijeg.1842454
2. Lazzarini, M., Marpu, P. R., & Ghedira, H. (2013). *Temperature-land cover interactions: The inversion of urban heat island phenomenon in desert city areas.* Remote Sensing of Environment, 130, 136–152. https://doi.org/10.1016/j.rse.2012.11.007
3. Bautista, A., Liu, G., Stuckmeyer, H., & Schafermeyer, B. (2022). *Employing NASA Earth Observations to Conduct Site Suitability Analyses on Residential Tree Planting Initiatives in Phoenix, AZ.* NASA DEVELOP National Program technical report.
4. Brown, C. F., et al. (2022). *Dynamic World, Near real-time global 10 m land use land cover mapping.* Scientific Data, 9, 251. https://doi.org/10.1038/s41597-022-01307-4
5. Roberts, D. R., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography, 40(8), 913–929. https://doi.org/10.1111/ecog.02881
6. Lundberg, S. M., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2, 56–67. https://doi.org/10.1038/s42256-019-0138-9
