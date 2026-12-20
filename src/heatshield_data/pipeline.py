from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject


MODEL_FEATURES = (
    "ndvi_median",
    "ndbi_median",
    "albedo_liang",
    "dw_water_frac",
    "dw_trees_frac",
    "dw_grass_frac",
    "dw_flooded_vegetation_frac",
    "dw_crops_frac",
    "dw_shrub_and_scrub_frac",
    "dw_built_frac",
    "dw_bare_frac",
    "ghsl_built_surface_frac",
    "ghsl_built_height_m",
    "elevation_m",
    "slope_deg",
)


@dataclass(frozen=True)
class GridSpec:
    crs: CRS
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_dataset(cls, dataset: rasterio.io.DatasetReader) -> "GridSpec":
        if dataset.crs is None:
            raise ValueError(f"{dataset.name}: CRS is missing")
        return cls(
            crs=dataset.crs,
            transform=dataset.transform,
            width=dataset.width,
            height=dataset.height,
        )


def validate_aligned_grid(path: Path, reference: GridSpec) -> None:
    with rasterio.open(path) as dataset:
        matches = (
            dataset.crs == reference.crs
            and dataset.width == reference.width
            and dataset.height == reference.height
            and dataset.transform.almost_equals(reference.transform)
        )
    if not matches:
        raise ValueError(f"{path}: grid does not match the Landsat reference")


def reproject_extensive(path: Path, target: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    """Area-weight an extensive raster onto the target grid.

    GHSL population and built-surface values are totals per source cell, so
    sum resampling preserves totals while the coverage layer distinguishes
    true zeros from cells outside the supplied source clip.
    """
    result = np.zeros((target.height, target.width), dtype="float64")
    coverage = np.zeros_like(result)
    with rasterio.open(path) as source:
        values = source.read(1, masked=True)
        valid = ~np.ma.getmaskarray(values) & np.isfinite(values.filled(np.nan))
        source_values = np.where(valid, values.filled(0), 0).astype("float64")
        source_coverage = valid.astype("float32")
        reproject(
            source=source_values,
            destination=result,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target.transform,
            dst_crs=target.crs,
            src_nodata=None,
            dst_nodata=0,
            resampling=Resampling.sum,
        )
        reproject(
            source=source_coverage,
            destination=coverage,
            src_transform=source.transform,
            src_crs=source.crs,
            dst_transform=target.transform,
            dst_crs=target.crs,
            src_nodata=0,
            dst_nodata=0,
            resampling=Resampling.average,
        )
    return result, coverage


def _read_named_raster(
    path: Path,
    reference: GridSpec | None = None,
) -> tuple[dict[str, np.ndarray], GridSpec]:
    if reference is not None:
        validate_aligned_grid(path, reference)
    with rasterio.open(path) as dataset:
        grid = GridSpec.from_dataset(dataset)
        names = dataset.descriptions
        if not all(names) or len(set(names)) != dataset.count:
            raise ValueError(f"{path}: every raster band needs a unique description")
        values = dataset.read(masked=True).filled(np.nan).astype("float64")
    values[~np.isfinite(values)] = np.nan
    return {str(name): values[index] for index, name in enumerate(names)}, grid


def _reproject_values_as_sum(
    values: np.ndarray,
    valid: np.ndarray,
    source_grid: GridSpec,
    target: GridSpec,
) -> tuple[np.ndarray, np.ndarray]:
    result = np.zeros((target.height, target.width), dtype="float64")
    coverage = np.zeros_like(result)
    reproject(
        source=np.where(valid, values, 0).astype("float64"),
        destination=result,
        src_transform=source_grid.transform,
        src_crs=source_grid.crs,
        dst_transform=target.transform,
        dst_crs=target.crs,
        src_nodata=None,
        dst_nodata=0,
        resampling=Resampling.sum,
    )
    reproject(
        source=valid.astype("float32"),
        destination=coverage,
        src_transform=source_grid.transform,
        src_crs=source_grid.crs,
        dst_transform=target.transform,
        dst_crs=target.crs,
        src_nodata=0,
        dst_nodata=0,
        resampling=Resampling.average,
    )
    return result, coverage


def _read_single_band(path: Path) -> tuple[np.ndarray, GridSpec]:
    with rasterio.open(path) as dataset:
        grid = GridSpec.from_dataset(dataset)
        values = dataset.read(1, masked=True).filled(np.nan).astype("float64")
    values[~np.isfinite(values)] = np.nan
    return values, grid


def _reproject_smod(paths: list[Path], target: GridSpec) -> np.ndarray:
    destination = np.zeros((target.height, target.width), dtype="float32")
    for path in paths:
        with rasterio.open(path) as source:
            tile = np.zeros_like(destination)
            reproject(
                source=source.read(1),
                destination=tile,
                src_transform=source.transform,
                src_crs=source.crs,
                dst_transform=target.transform,
                dst_crs=target.crs,
                src_nodata=source.nodata,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
        destination = np.maximum(destination, tile)
    return destination


def _reproject_ghsl(
    raw_dir: Path,
    city: str,
    target: GridSpec,
) -> dict[str, np.ndarray]:
    ghsl_dir = raw_dir / "ghsl"
    built_surface_path = ghsl_dir / f"heatshield_{city}_ghsl_built_s_2020_native.tif"
    built_height_path = ghsl_dir / f"heatshield_{city}_ghsl_built_h_2018_native.tif"
    population_path = ghsl_dir / f"heatshield_{city}_ghsl_pop_2020_native.tif"

    built_surface, source_grid = _read_single_band(built_surface_path)
    built_height, height_grid = _read_single_band(built_height_path)
    if height_grid != source_grid:
        raise ValueError(f"{built_height_path}: grid does not match GHSL built surface")

    valid_built = np.isfinite(built_surface) & np.isfinite(built_height)
    surface_target, coverage = _reproject_values_as_sum(
        built_surface, valid_built, source_grid, target
    )
    height_numerator, _ = _reproject_values_as_sum(
        built_surface * built_height, valid_built, source_grid, target
    )
    height_target = np.divide(
        height_numerator,
        surface_target,
        out=np.zeros_like(height_numerator),
        where=surface_target > 0,
    )
    population_target, population_coverage = reproject_extensive(population_path, target)
    coverage = np.minimum(coverage, population_coverage)

    return {
        "ghsl_built_surface_m2": surface_target,
        "ghsl_built_height_m": height_target,
        "ghsl_population_2020": population_target,
        "ghsl_coverage": coverage,
    }


def build_city_frame(raw_dir: Path, city: str) -> pd.DataFrame:
    landsat_path = raw_dir / "landsat" / f"heatshield_{city}_landsat_summer_2021_2025.tif"
    landsat, grid = _read_named_raster(landsat_path)
    dynamic_world, _ = _read_named_raster(
        raw_dir / "dynamic_world" / f"heatshield_{city}_dw_summer_2021_2025.tif",
        grid,
    )
    worldcover, _ = _read_named_raster(
        raw_dir / "dynamic_world" / f"heatshield_{city}_worldcover_2021_val.tif",
        grid,
    )
    terrain, _ = _read_named_raster(
        raw_dir / "dem" / f"heatshield_{city}_dem_glo30_100m.tif",
        grid,
    )
    ghsl = _reproject_ghsl(raw_dir, city, grid)
    smod_paths = sorted((raw_dir / "ghsl").glob("GHS_SMOD*.tif"))
    if not smod_paths:
        raise ValueError(f"{raw_dir / 'ghsl'}: GHS-SMOD tiles are missing")
    smod = _reproject_smod(smod_paths, grid)

    row, column = np.indices((grid.height, grid.width))
    x = (
        grid.transform.c
        + (column + 0.5) * grid.transform.a
        + (row + 0.5) * grid.transform.b
    )
    y = (
        grid.transform.f
        + (column + 0.5) * grid.transform.d
        + (row + 0.5) * grid.transform.e
    )
    block_x = np.floor_divide(x, 1_000).astype("int64")
    block_y = np.floor_divide(y, 1_000).astype("int64")
    frame = pd.DataFrame(
        {
            "cell_id": [
                f"{city}_r{r:04d}_c{c:04d}"
                for r, c in zip(row.ravel(), column.ravel(), strict=True)
            ],
            "city": city,
            "row": row.ravel(),
            "column": column.ravel(),
            "x": x.ravel(),
            "y": y.ravel(),
            "spatial_block_1km": [
                f"{city}_x{bx:06d}_y{by:06d}"
                for bx, by in zip(block_x.ravel(), block_y.ravel(), strict=True)
            ],
            "crs_epsg": grid.crs.to_epsg(),
            **{name: values.ravel() for name, values in landsat.items()},
            **{name: values.ravel() for name, values in dynamic_world.items()},
            **{name: values.ravel() for name, values in terrain.items()},
            **{name: values.ravel() for name, values in ghsl.items()},
            **{name: values.ravel() for name, values in worldcover.items()},
            "ghsl_smod_class": smod.ravel().astype("int16"),
            "is_urban": (smod.ravel() >= 21),
        }
    )
    return add_engineered_features(frame)


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["ghsl_built_surface_frac"] = (
        result["ghsl_built_surface_m2"] / 10_000.0
    ).clip(0, 1)
    vegetation_columns = [
        "dw_trees_frac",
        "dw_grass_frac",
        "dw_flooded_vegetation_frac",
        "dw_crops_frac",
        "dw_shrub_and_scrub_frac",
    ]
    result["dw_vegetation_frac"] = result[vegetation_columns].sum(axis=1).clip(0, 1)
    result["vegetation_deficit"] = (1 - result["dw_vegetation_frac"]).clip(0, 1)
    return result


def filter_model_rows(frame: pd.DataFrame) -> pd.DataFrame:
    required = ["lst_median_c", *MODEL_FEATURES]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Required model columns are missing: {missing}")
    finite = np.isfinite(frame[required].to_numpy(dtype="float64")).all(axis=1)
    keep = (
        frame["is_urban"].astype(bool)
        & frame["lst_qa_valid_flag"].ge(1)
        & frame["ghsl_coverage"].gt(0)
        & finite
    )
    return frame.loc[keep].reset_index(drop=True)


def validate_source_consistency(frame: pd.DataFrame) -> None:
    thermal = frame[["lst_median_k", "lst_median_c"]].dropna()
    if not np.allclose(
        thermal["lst_median_k"] - thermal["lst_median_c"],
        273.15,
        atol=0.05,
    ):
        raise ValueError("Landsat Kelvin and Celsius bands are inconsistent")

    qa = frame[["lst_valid_obs_count", "lst_qa_valid_flag"]].dropna()
    expected_qa = qa["lst_valid_obs_count"].ge(5).astype("float64")
    if not np.array_equal(qa["lst_qa_valid_flag"].to_numpy(), expected_qa.to_numpy()):
        raise ValueError("Landsat QA flag does not match the five-observation rule")

    probability_columns = [
        "dw_water_frac",
        "dw_trees_frac",
        "dw_grass_frac",
        "dw_flooded_vegetation_frac",
        "dw_crops_frac",
        "dw_shrub_and_scrub_frac",
        "dw_built_frac",
        "dw_bare_frac",
        "dw_snow_and_ice_frac",
    ]
    probability_sum = frame[probability_columns].sum(axis=1, min_count=len(probability_columns))
    valid_sum = probability_sum.dropna()
    if not np.allclose(valid_sum, 1.0, atol=0.005):
        raise ValueError("Dynamic World probabilities do not sum to one")

    for column in ("ndvi_median", "ndbi_median"):
        values = frame[column].dropna()
        if not values.between(-1, 1).all():
            raise ValueError(f"{column} contains values outside [-1, 1]")


def summarize_quality(full_frame: pd.DataFrame, model_frame: pd.DataFrame) -> pd.DataFrame:
    cities = sorted(full_frame["city"].unique().tolist())
    records: list[dict[str, int | str]] = []
    for city in [*cities, "ALL"]:
        source = full_frame if city == "ALL" else full_frame.loc[full_frame["city"] == city]
        model = model_frame if city == "ALL" else model_frame.loc[model_frame["city"] == city]
        urban = source["is_urban"].astype(bool)
        landsat_valid = urban & source["lst_qa_valid_flag"].ge(1)
        ghsl_covered = landsat_valid & source["ghsl_coverage"].gt(0)
        records.append(
            {
                "city": city,
                "footprint_cells": len(source),
                "urban_cells": int(urban.sum()),
                "urban_landsat_qa_cells": int(landsat_valid.sum()),
                "urban_ghsl_covered_cells": int(ghsl_covered.sum()),
                "model_ready_cells": len(model),
            }
        )
    return pd.DataFrame.from_records(records)
