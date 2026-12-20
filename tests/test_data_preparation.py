from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from heatshield_data.pipeline import (
    MODEL_FEATURES,
    GridSpec,
    add_engineered_features,
    build_city_frame,
    filter_model_rows,
    reproject_extensive,
    summarize_quality,
    validate_source_consistency,
    validate_aligned_grid,
)
from heatshield_data.reporting import write_delivery_outputs, worldcover_crosscheck


def write_raster(
    path: Path,
    values: np.ndarray,
    descriptions: tuple[str, ...],
    *,
    transform=None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if values.ndim == 2:
        values = values[np.newaxis, ...]
    transform = transform or from_origin(0, 200, 100, 100)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[2],
        height=values.shape[1],
        count=values.shape[0],
        dtype="float32",
        crs="EPSG:32637",
        transform=transform,
    ) as dataset:
        dataset.write(values.astype("float32"))
        dataset.descriptions = descriptions


def test_filter_model_rows_enforces_project_qa_without_removing_hot_valid_cells() -> None:
    frame = pd.DataFrame(
        {
            "cell_id": ["kept", "rural", "low_qa", "missing_ghsl", "missing_feature"],
            "is_urban": [True, False, True, True, True],
            "lst_qa_valid_flag": [1, 1, 0, 1, 1],
            "ghsl_coverage": [1, 1, 1, 0, 1],
            "lst_median_c": [61.7, 45.0, 48.0, 50.0, np.nan],
            "ndvi_median": [0.1, 0.2, 0.3, 0.2, 0.1],
            "ndbi_median": [0.2, 0.1, 0.0, 0.1, 0.2],
            "albedo_liang": [0.63, 0.2, 0.2, 0.2, 0.2],
            **{name: [0.1] * 5 for name in MODEL_FEATURES if name not in {
                "ndvi_median", "ndbi_median", "albedo_liang"
            }},
        }
    )

    cleaned = filter_model_rows(frame)

    assert cleaned["cell_id"].tolist() == ["kept"]
    assert cleaned.iloc[0]["lst_median_c"] == pytest.approx(61.7)
    assert cleaned.iloc[0]["albedo_liang"] == pytest.approx(0.63)


def test_add_engineered_features_creates_bounded_interpretable_layers() -> None:
    frame = pd.DataFrame(
        {
            "ghsl_built_surface_m2": [2500.0],
            "dw_trees_frac": [0.10],
            "dw_grass_frac": [0.20],
            "dw_flooded_vegetation_frac": [0.05],
            "dw_crops_frac": [0.15],
            "dw_shrub_and_scrub_frac": [0.10],
        }
    )

    result = add_engineered_features(frame)

    assert result.loc[0, "ghsl_built_surface_frac"] == pytest.approx(0.25)
    assert result.loc[0, "dw_vegetation_frac"] == pytest.approx(0.60)
    assert result.loc[0, "vegetation_deficit"] == pytest.approx(0.40)
    assert "ghsl_population_2020" not in MODEL_FEATURES
    assert "dw_valid_obs_count" not in MODEL_FEATURES
    assert "dw_snow_and_ice_frac" not in MODEL_FEATURES


def test_reproject_extensive_preserves_sum_for_aligned_aggregation(tmp_path: Path) -> None:
    source_path = tmp_path / "source.tif"
    with rasterio.open(
        source_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:32637",
        transform=from_origin(0, 200, 100, 100),
    ) as dataset:
        dataset.write(np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32"), 1)

    target = GridSpec(
        crs=rasterio.crs.CRS.from_epsg(32637),
        transform=from_origin(0, 200, 200, 200),
        width=1,
        height=1,
    )

    result, coverage = reproject_extensive(source_path, target)

    assert result[0, 0] == pytest.approx(10.0)
    assert coverage[0, 0] == pytest.approx(1.0)


def test_validate_aligned_grid_rejects_shifted_raster(tmp_path: Path) -> None:
    reference = GridSpec(
        crs=rasterio.crs.CRS.from_epsg(32637),
        transform=from_origin(0, 200, 100, 100),
        width=2,
        height=2,
    )
    shifted_path = tmp_path / "shifted.tif"
    with rasterio.open(
        shifted_path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="float32",
        crs="EPSG:32637",
        transform=from_origin(100, 200, 100, 100),
    ) as dataset:
        dataset.write(np.ones((2, 2), dtype="float32"), 1)

    with pytest.raises(ValueError, match="grid does not match"):
        validate_aligned_grid(shifted_path, reference)


def test_build_city_frame_joins_real_rasters_and_marks_model_rows(tmp_path: Path) -> None:
    city = "testcity"
    landsat_names = (
        "lst_median_k",
        "lst_median_c",
        "lst_std_c",
        "lst_valid_obs_count",
        "lst_qa_valid_flag",
        "ndvi_median",
        "ndbi_median",
        "albedo_liang",
    )
    landsat = np.array([
        [[320, 321], [322, 323]],
        [[46.85, 47.85], [48.85, 49.85]],
        [[3, 3], [3, 3]],
        [[20, 20], [2, 20]],
        [[1, 1], [0, 1]],
        [[0.2, 0.3], [0.4, 0.5]],
        [[0.1, 0.1], [0.1, 0.1]],
        [[0.2, 0.2], [0.2, 0.2]],
    ])
    write_raster(
        tmp_path / "landsat" / f"heatshield_{city}_landsat_summer_2021_2025.tif",
        landsat,
        landsat_names,
    )

    dw_names = (
        "dw_water_frac", "dw_trees_frac", "dw_grass_frac",
        "dw_flooded_vegetation_frac", "dw_crops_frac",
        "dw_shrub_and_scrub_frac", "dw_built_frac", "dw_bare_frac",
        "dw_snow_and_ice_frac", "dw_valid_obs_count",
    )
    dw = np.full((10, 2, 2), 0.1)
    dw[9] = 100
    write_raster(
        tmp_path / "dynamic_world" / f"heatshield_{city}_dw_summer_2021_2025.tif",
        dw,
        dw_names,
    )
    write_raster(
        tmp_path / "dynamic_world" / f"heatshield_{city}_worldcover_2021_val.tif",
        np.full((8, 2, 2), 0.125),
        (
            "wc_trees_frac", "wc_shrub_frac", "wc_grass_frac", "wc_crops_frac",
            "wc_built_frac", "wc_bare_frac", "wc_water_frac", "wc_wetland_frac",
        ),
    )
    write_raster(
        tmp_path / "dem" / f"heatshield_{city}_dem_glo30_100m.tif",
        np.array([[[600, 610], [620, 630]], [[1, 2], [3, 4]]]),
        ("elevation_m", "slope_deg"),
    )
    write_raster(
        tmp_path / "ghsl" / "GHS_SMOD_test.tif",
        np.array([[30, 11], [21, 30]]),
        ("smod",),
    )
    write_raster(
        tmp_path / "ghsl" / f"heatshield_{city}_ghsl_built_s_2020_native.tif",
        np.array([[2500, 0], [1000, 5000]]),
        ("ghsl_built_s_2020",),
    )
    write_raster(
        tmp_path / "ghsl" / f"heatshield_{city}_ghsl_built_h_2018_native.tif",
        np.array([[10, 0], [5, 20]]),
        ("ghsl_built_h_anbh_2018",),
    )
    write_raster(
        tmp_path / "ghsl" / f"heatshield_{city}_ghsl_pop_2020_native.tif",
        np.array([[100, 0], [20, 200]]),
        ("ghsl_pop_2020",),
    )

    full_frame = build_city_frame(tmp_path, city)
    model_frame = filter_model_rows(full_frame)

    assert len(full_frame) == 4
    assert model_frame["cell_id"].tolist() == ["testcity_r0000_c0000", "testcity_r0001_c0001"]
    assert model_frame["ghsl_built_surface_frac"].tolist() == pytest.approx([0.25, 0.50])
    assert model_frame["ghsl_built_height_m"].tolist() == pytest.approx([10.0, 20.0])
    assert model_frame["ghsl_population_2020"].tolist() == pytest.approx([100.0, 200.0])
    assert model_frame["x"].tolist() == pytest.approx([50.0, 150.0])
    assert model_frame["y"].tolist() == pytest.approx([150.0, 50.0])
    assert model_frame["spatial_block_1km"].tolist() == [
        "testcity_x000000_y000000",
        "testcity_x000000_y000000",
    ]


def test_validate_source_consistency_rejects_incorrect_kelvin_conversion() -> None:
    frame = pd.DataFrame(
        {
            "lst_median_k": [320.0],
            "lst_median_c": [50.0],
            "lst_valid_obs_count": [8.0],
            "lst_qa_valid_flag": [1.0],
            "ndvi_median": [0.2],
            "ndbi_median": [0.1],
            "dw_water_frac": [0.1],
            "dw_trees_frac": [0.1],
            "dw_grass_frac": [0.1],
            "dw_flooded_vegetation_frac": [0.1],
            "dw_crops_frac": [0.1],
            "dw_shrub_and_scrub_frac": [0.1],
            "dw_built_frac": [0.1],
            "dw_bare_frac": [0.1],
            "dw_snow_and_ice_frac": [0.2],
        }
    )

    with pytest.raises(ValueError, match="Kelvin"):
        validate_source_consistency(frame)


def test_validate_source_consistency_accepts_small_export_resampling_noise() -> None:
    frame = pd.DataFrame(
        {
            "lst_median_k": [320.0],
            "lst_median_c": [46.81],
            "lst_valid_obs_count": [8.0],
            "lst_qa_valid_flag": [1.0],
            "ndvi_median": [0.2],
            "ndbi_median": [0.1],
            "dw_water_frac": [0.1],
            "dw_trees_frac": [0.1],
            "dw_grass_frac": [0.1],
            "dw_flooded_vegetation_frac": [0.1],
            "dw_crops_frac": [0.1],
            "dw_shrub_and_scrub_frac": [0.1],
            "dw_built_frac": [0.1],
            "dw_bare_frac": [0.1],
            "dw_snow_and_ice_frac": [0.2],
        }
    )

    validate_source_consistency(frame)


def test_summarize_quality_reports_sequential_filter_counts() -> None:
    full = pd.DataFrame(
        {
            "city": ["a", "a", "a", "b"],
            "is_urban": [True, True, False, True],
            "lst_qa_valid_flag": [1, 0, 1, 1],
            "ghsl_coverage": [1, 1, 1, 0],
        }
    )
    model = full.iloc[[0]].copy()

    summary = summarize_quality(full, model).set_index("city")

    assert summary.loc["a", "footprint_cells"] == 3
    assert summary.loc["a", "urban_cells"] == 2
    assert summary.loc["a", "urban_landsat_qa_cells"] == 1
    assert summary.loc["a", "urban_ghsl_covered_cells"] == 1
    assert summary.loc["a", "model_ready_cells"] == 1
    assert summary.loc["b", "model_ready_cells"] == 0
    assert summary.loc["ALL", "footprint_cells"] == 4
    assert summary.loc["ALL", "model_ready_cells"] == 1


def test_worldcover_crosscheck_reports_class_mae_by_city() -> None:
    frame = pd.DataFrame(
        {
            "city": ["a", "a"],
            "dw_trees_frac": [0.2, 0.4],
            "wc_trees_frac": [0.1, 0.7],
            "dw_grass_frac": [0.1, 0.1],
            "wc_grass_frac": [0.1, 0.1],
            "dw_crops_frac": [0.1, 0.1],
            "wc_crops_frac": [0.1, 0.1],
            "dw_shrub_and_scrub_frac": [0.1, 0.1],
            "wc_shrub_frac": [0.1, 0.1],
            "dw_built_frac": [0.1, 0.1],
            "wc_built_frac": [0.1, 0.1],
            "dw_bare_frac": [0.1, 0.1],
            "wc_bare_frac": [0.1, 0.1],
            "dw_water_frac": [0.1, 0.1],
            "wc_water_frac": [0.1, 0.1],
        }
    )

    result = worldcover_crosscheck(frame)
    trees = result.loc[(result["city"] == "a") & (result["class"] == "trees")].iloc[0]

    assert trees["cells"] == 2
    assert trees["mean_absolute_difference"] == pytest.approx(0.2)


def test_write_delivery_outputs_round_trips_model_data_and_figures(tmp_path: Path) -> None:
    rows = []
    for index, city in enumerate(["diyarbakir", "sanliurfa", "eskisehir"]):
        for offset in range(4):
            row = {
                "cell_id": f"{city}_{offset}",
                "city": city,
                "is_urban": True,
                "lst_qa_valid_flag": 1,
                "ghsl_coverage": 1,
                "lst_median_c": 40 + index + offset,
                "lst_valid_obs_count": 20 + offset,
                "ghsl_population_2020": 100 + offset,
                "dw_vegetation_frac": 0.2 + offset * 0.1,
                "vegetation_deficit": 0.8 - offset * 0.1,
            }
            row.update({name: 0.1 + offset * 0.01 for name in MODEL_FEATURES})
            for stem in ("trees", "grass", "crops", "built", "bare", "water"):
                row[f"wc_{stem}_frac"] = row[f"dw_{stem}_frac"]
            row["wc_shrub_frac"] = row["dw_shrub_and_scrub_frac"]
            rows.append(row)
    model = pd.DataFrame(rows)
    full = model.copy()

    paths = write_delivery_outputs(full, model, tmp_path)

    csv_frame = pd.read_csv(paths["model_csv"])
    parquet_frame = pd.read_parquet(paths["model_parquet"])
    assert len(csv_frame) == len(model)
    assert len(parquet_frame) == len(model)
    assert paths["qa_summary"].is_file()
    assert paths["data_dictionary"].is_file()
    assert paths["population_summary"].is_file()
    assert len(paths["figures"]) == 5
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in paths["figures"])
