from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

matplotlib_cache = Path(tempfile.gettempdir()) / "heatshield-matplotlib"
matplotlib_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .pipeline import MODEL_FEATURES, summarize_quality


CITY_ORDER = ["diyarbakir", "sanliurfa", "eskisehir"]
CITY_LABELS = {
    "diyarbakir": "Diyarbakır",
    "sanliurfa": "Şanlıurfa",
    "eskisehir": "Eskişehir",
}
CITY_COLORS = {
    "diyarbakir": "#C65D3B",
    "sanliurfa": "#D09A3A",
    "eskisehir": "#3F7C85",
}
WORLDCOVER_PAIRS = {
    "trees": ("dw_trees_frac", "wc_trees_frac"),
    "grass": ("dw_grass_frac", "wc_grass_frac"),
    "crops": ("dw_crops_frac", "wc_crops_frac"),
    "shrub": ("dw_shrub_and_scrub_frac", "wc_shrub_frac"),
    "built": ("dw_built_frac", "wc_built_frac"),
    "bare": ("dw_bare_frac", "wc_bare_frac"),
    "water": ("dw_water_frac", "wc_water_frac"),
}


def worldcover_crosscheck(frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    cities = sorted(frame["city"].unique().tolist())
    for city in [*cities, "ALL"]:
        source = frame if city == "ALL" else frame.loc[frame["city"] == city]
        for label, (dynamic_world, worldcover) in WORLDCOVER_PAIRS.items():
            pair = source[[dynamic_world, worldcover]].replace([np.inf, -np.inf], np.nan).dropna()
            correlation = (
                pair[dynamic_world].corr(pair[worldcover])
                if len(pair) > 1 and pair.nunique().min() > 1
                else np.nan
            )
            records.append(
                {
                    "city": city,
                    "class": label,
                    "cells": len(pair),
                    "mean_absolute_difference": (
                        float((pair[dynamic_world] - pair[worldcover]).abs().mean())
                        if len(pair)
                        else np.nan
                    ),
                    "pearson_correlation": correlation,
                }
            )
    return pd.DataFrame.from_records(records)


def _feature_summary(model_frame: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, float | int | str]] = []
    columns = ["lst_median_c", *MODEL_FEATURES]
    for city in [*sorted(model_frame["city"].unique().tolist()), "ALL"]:
        source = model_frame if city == "ALL" else model_frame.loc[model_frame["city"] == city]
        for column in columns:
            values = source[column].replace([np.inf, -np.inf], np.nan).dropna()
            records.append(
                {
                    "city": city,
                    "variable": column,
                    "count": len(values),
                    "mean": values.mean(),
                    "std": values.std(),
                    "min": values.min(),
                    "median": values.median(),
                    "max": values.max(),
                }
            )
    return pd.DataFrame.from_records(records)


def _population_summary(
    full_frame: pd.DataFrame,
    model_frame: pd.DataFrame,
) -> pd.DataFrame:
    records: list[dict[str, float | str]] = []
    cities = sorted(full_frame["city"].unique().tolist())
    for city in [*cities, "ALL"]:
        source = full_frame if city == "ALL" else full_frame.loc[full_frame["city"] == city]
        model = model_frame if city == "ALL" else model_frame.loc[model_frame["city"] == city]
        covered = source["ghsl_coverage"].gt(0)
        urban = covered & source["is_urban"].astype(bool)
        records.append(
            {
                "city": city,
                "covered_footprint_population": source.loc[
                    covered, "ghsl_population_2020"
                ].sum(),
                "urban_population_before_qa": source.loc[
                    urban, "ghsl_population_2020"
                ].sum(),
                "model_ready_population": model["ghsl_population_2020"].sum(),
            }
        )
    return pd.DataFrame.from_records(records)


def _data_dictionary(columns: list[str]) -> pd.DataFrame:
    descriptions = {
        "cell_id": "Stable city, row and column identifier for the 100 m grid cell.",
        "city": "Study city.",
        "x": "Easting of the 100 m cell centre in the city UTM CRS.",
        "y": "Northing of the 100 m cell centre in the city UTM CRS.",
        "spatial_block_1km": "Deterministic 1 km UTM block identifier for spatial cross-validation.",
        "crs_epsg": "EPSG code of the city UTM coordinate reference system.",
        "lst_median_c": "Median valid June-August Landsat surface temperature across 2021-2025, °C.",
        "lst_std_c": "Standard deviation of valid Landsat surface temperature observations, °C.",
        "lst_valid_obs_count": "Count of valid Landsat observations contributing to the composite.",
        "lst_qa_valid_flag": "One when at least five valid Landsat observations are available.",
        "ghsl_population_2020": "Area-weighted 2020 GHSL residential population estimate; exposure only.",
        "ghsl_smod_class": "2020 GHSL Degree of Urbanisation settlement class.",
        "is_urban": "True for GHSL-SMOD classes 21, 22, 23 or 30.",
        "dw_valid_obs_count": "Dynamic World observation count; quality field only.",
        "dw_vegetation_frac": "Sum of Dynamic World vegetation-related probabilities.",
        "vegetation_deficit": "One minus Dynamic World vegetation probability; interpretation layer.",
    }
    records = []
    for column in columns:
        if column == "lst_median_c":
            role = "target"
        elif column in MODEL_FEATURES:
            role = "model_feature"
        elif column.startswith("wc_"):
            role = "external_validation"
        elif column in {"ghsl_population_2020", "dw_vegetation_frac", "vegetation_deficit"}:
            role = "exposure_or_interpretation"
        elif column in {
            "cell_id", "city", "row", "column", "x", "y",
            "spatial_block_1km", "crs_epsg",
        }:
            role = "identifier_or_location"
        else:
            role = "quality_or_context"
        records.append(
            {
                "column": column,
                "role": role,
                "used_in_lst_model": column in MODEL_FEATURES,
                "description": descriptions.get(column, column.replace("_", " ").capitalize() + "."),
            }
        )
    return pd.DataFrame.from_records(records)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _create_figures(
    full_frame: pd.DataFrame,
    model_frame: pd.DataFrame,
    figure_dir: Path,
) -> list[Path]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    quality = summarize_quality(full_frame, model_frame).query("city != 'ALL'")
    quality = quality.set_index("city").reindex(CITY_ORDER).reset_index()
    paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    stages = ["urban_cells", "urban_landsat_qa_cells", "model_ready_cells"]
    labels = ["Urban mask", "Landsat QA", "Model-ready"]
    x = np.arange(len(CITY_ORDER))
    width = 0.24
    for index, (stage, label) in enumerate(zip(stages, labels, strict=True)):
        ax.bar(x + (index - 1) * width, quality[stage], width, label=label)
    ax.set_xticks(x, [CITY_LABELS[city] for city in CITY_ORDER])
    ax.set_ylabel("100 m cells")
    ax.set_title("Sequential data coverage")
    ax.legend(frameon=False, ncols=3)
    ax.grid(axis="y", alpha=0.2)
    path = figure_dir / "01_qa_coverage.png"
    _save_figure(fig, path)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = np.linspace(model_frame["lst_median_c"].min(), model_frame["lst_median_c"].max(), 35)
    for city in CITY_ORDER:
        values = model_frame.loc[model_frame["city"] == city, "lst_median_c"]
        ax.hist(values, bins=bins, density=True, histtype="step", linewidth=2,
                label=CITY_LABELS[city], color=CITY_COLORS[city])
    ax.set_xlabel("Median summer LST (°C)")
    ax.set_ylabel("Density")
    ax.set_title("Surface-temperature distribution by city")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    path = figure_dir / "02_lst_distribution.png"
    _save_figure(fig, path)
    paths.append(path)

    correlations = model_frame[["lst_median_c", *MODEL_FEATURES]].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlations)), correlations.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(correlations)), correlations.columns, fontsize=7)
    ax.set_title("Feature correlation matrix")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
    path = figure_dir / "03_feature_correlations.png"
    _save_figure(fig, path)
    paths.append(path)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, city in zip(axes, CITY_ORDER, strict=True):
        source = model_frame.loc[model_frame["city"] == city]
        if len(source) > 5_000:
            source = source.sample(5_000, random_state=42)
        ax.scatter(source["ndvi_median"], source["lst_median_c"], s=6, alpha=0.2,
                   color=CITY_COLORS[city], edgecolors="none")
        ax.set_title(CITY_LABELS[city])
        ax.set_xlabel("NDVI median")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Median summer LST (°C)")
    fig.suptitle("Vegetation and surface temperature", y=1.02)
    path = figure_dir / "04_ndvi_lst_relationship.png"
    _save_figure(fig, path)
    paths.append(path)

    cover_columns = ["dw_trees_frac", "dw_crops_frac", "dw_built_frac", "dw_bare_frac"]
    cover_labels = ["Trees", "Crops", "Built", "Bare"]
    means = model_frame.groupby("city")[cover_columns].mean().reindex(CITY_ORDER)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(CITY_ORDER))
    width = 0.18
    for index, (column, label) in enumerate(zip(cover_columns, cover_labels, strict=True)):
        ax.bar(x + (index - 1.5) * width, means[column], width, label=label)
    ax.set_xticks(x, [CITY_LABELS[city] for city in CITY_ORDER])
    ax.set_ylabel("Mean Dynamic World probability")
    ax.set_title("Land-cover profile of model-ready cells")
    ax.legend(frameon=False, ncols=4)
    ax.grid(axis="y", alpha=0.2)
    path = figure_dir / "05_land_cover_profile.png"
    _save_figure(fig, path)
    paths.append(path)

    return paths


def write_delivery_outputs(
    full_frame: pd.DataFrame,
    model_frame: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path | list[Path]]:
    table_dir = output_dir / "tables"
    figure_dir = output_dir / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    model_csv = output_dir / "heatshield_model_ready.csv"
    model_parquet = output_dir / "heatshield_model_ready.parquet"
    model_frame.to_csv(model_csv, index=False, float_format="%.8g")
    model_frame.to_parquet(model_parquet, index=False)

    qa_summary = table_dir / "qa_city_summary.csv"
    summarize_quality(full_frame, model_frame).to_csv(qa_summary, index=False)
    _feature_summary(model_frame).to_csv(table_dir / "feature_summary.csv", index=False)
    worldcover_crosscheck(model_frame).to_csv(
        table_dir / "worldcover_crosscheck.csv", index=False
    )
    population_summary = table_dir / "population_aggregation_summary.csv"
    _population_summary(full_frame, model_frame).to_csv(population_summary, index=False)
    urban = full_frame.loc[full_frame["is_urban"]]
    pd.DataFrame(
        {
            "column": urban.columns,
            "missing_or_nonfinite_cells": [
                int((~np.isfinite(urban[column])).sum())
                if pd.api.types.is_numeric_dtype(urban[column])
                else int(urban[column].isna().sum())
                for column in urban.columns
            ],
        }
    ).to_csv(table_dir / "missing_values_urban.csv", index=False)

    data_dictionary = table_dir / "data_dictionary.csv"
    _data_dictionary(model_frame.columns.tolist()).to_csv(data_dictionary, index=False)
    manifest = {
        "target": "lst_median_c",
        "model_features": list(MODEL_FEATURES),
        "excluded_from_lst_model": {
            "ghsl_population_2020": "Exposure layer, not a physical LST predictor.",
            "x_y_and_city": "Location identifiers retained for spatial validation only.",
            "spatial_block_1km": "Grouping key retained for spatial cross-validation only.",
            "landsat_and_dynamic_world_counts": "Quality fields, not physical predictors.",
            "worldcover_columns": "External land-cover cross-check only.",
            "dw_snow_and_ice_frac": "Reference probability omitted to avoid compositional redundancy.",
        },
        "random_seed": 42,
    }
    (table_dir / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    figures = _create_figures(full_frame, model_frame, figure_dir)
    return {
        "model_csv": model_csv,
        "model_parquet": model_parquet,
        "qa_summary": qa_summary,
        "data_dictionary": data_dictionary,
        "population_summary": population_summary,
        "figures": figures,
    }
