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

## Collected Raw Data & Planned Formats

Raw datasets are organized under `data/raw/` (`GeoTIFF`, `CSV/XLS`, and `OSM PBF`), with `GeoParquet` and `GeoPackage` planned for processed 100 m UTM grids:

| Dataset | Source | Coverage / Epoch | Format | Planned Role |
|---|---|---|---|---|
| **Landsat 8 & 9 Collection 2 Level-2** | USGS (via Google Earth Engine) | June–August 2021–2025 | `GeoTIFF` | Five-year median composite of valid summer observations for LST, NDVI, NDBI, and albedo, with observation-count and QA layers |
| **Dynamic World V1 & ESA WorldCover** | Google / ESA (via GEE) | Summer 2021–2025 (`DW`); 2021 (`WorldCover`) | `GeoTIFF` | 10 m land-cover probability fractions aggregated to 100 m cells (`WorldCover` retained for external cross-checking) |
| **Copernicus DEM GLO-30** | ESA / Copernicus | Static 30 m DEM | `GeoTIFF` | Terrain elevation and slope controls |
| **GHSL P2023A (`SMOD`, `BUILT_S`, `POP`, `BUILT_H`)** | European Commission JRC | 2020 (`BUILT_H`: 2018) | `GeoTIFF` (`ESRI:54009`) | Urban study boundaries, built-up surface/height features, and area-weighted residential population exposure |
| **OpenStreetMap Turkey Extract** | OpenStreetMap / Geofabrik | Snapshot (`~654 MB`) | `PBF` *(external link)* | Supplementary green space, water, and road network context |
| **2025 Demographic Tables** | TurkStat (`TÜİK` ADNKS) | 2025 | `CSV` / `XLS` | Provincial and district demographic context retained strictly at its published administrative scale |

> **Note on OpenStreetMap PBF Size:** Because the raw Geofabrik Turkey extract (`turkey-latest.osm.pbf`, ~654 MB) exceeds GitHub's 100 MB per-file limit, it is not tracked directly in Git; download instructions are provided in `data/raw/osm/README.md` (`https://download.geofabrik.de/europe/turkey.html`).

---

## Planned Machine Learning & Prioritization Approach

1. **Preprocessing & Leakage Prevention:** Cloud and thermal-quality filtering, snapped 100 m UTM grid alignment, area-weighted aggregation with population-total checks, and explicit missing-data reporting. All scaling, feature selection, and hyperparameter tuning will remain strictly inside training folds. Population and provincial TÜİK indicators will never be used as LST model predictors.
2. **Physical LST Modeling & Validation:** **Histogram-Based Gradient Boosting Regression** is proposed as the main model, benchmarked against Linear Regression, Ridge, Random Forest, XGBoost, and CatBoost using identical spatial cross-validation folds and **Leave-One-City-Out (LOCO)** transfer tests (`R²`, `MAE`, `RMSE`).
3. **Explainability & Within-City Priority Index:** `SHAP` will explain model associations. The proposed priority index will combine modeled heat and residential population after within-city normalization using equal initial weights alongside weight-sensitivity checks, while vegetation deficit will be reported as a separate intervention indicator.

---

## Reproducible Data Preparation

The current data-preparation stage uses the supplied 2021–2025 five-year summer composites directly. It does not require separate annual files because the study target is typical summer surface heat rather than a year-to-year trend. The pipeline aligns all layers to each city's 100 m Landsat grid, applies the GHSL urban mask and Landsat QA rule, derives interpretable features, and writes model-ready CSV and Parquet files together with QA tables and EDA figures.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-data-preparation.txt
.venv/bin/python scripts/run_data_preparation.py
.venv/bin/pytest -q tests/test_data_preparation.py
```

The output keeps physical values in their original units. Any scaling or feature selection must be fitted only on training folds during model development. The `spatial_block_1km` field is a grouping key for spatial cross-validation, while `city` supports Leave-One-City-Out evaluation. Population is retained as an exposure variable and is not included among the LST predictors.

## Repository Structure (Data Preparation Stage)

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
