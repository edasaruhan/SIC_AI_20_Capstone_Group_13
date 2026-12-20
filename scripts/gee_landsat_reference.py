"""Reference Google Earth Engine export for the existing Landsat composites."""
from __future__ import annotations

import os

import ee


GEE_PROJECT = os.environ.get("GEE_PROJECT", "versatile-skein-515221-m8")

CITY_GRIDS = {
    "diyarbakir": {
        "epsg": "EPSG:32637",
        "bounds": [593600.0, 4188500.0, 618400.0, 4209100.0],
    },
    "sanliurfa": {
        "epsg": "EPSG:32637",
        "bounds": [472900.0, 4100800.0, 488900.0, 4122400.0],
    },
    "eskisehir": {
        "epsg": "EPSG:32636",
        "bounds": [278300.0, 4395500.0, 305000.0, 4415600.0],
    },
}


def mask_and_scale_landsat_c2_l2(image: ee.Image) -> ee.Image:
    """Apply Landsat C2 L2 quality masks and official scale factors."""
    qa = image.select("QA_PIXEL")
    cloud_free = qa.bitwiseAnd(0b111111).eq(0)
    no_saturation = image.select("QA_RADSAT").eq(0)
    acceptable_uncertainty = image.select("ST_QA").multiply(0.01).lte(3.0)
    mask = cloud_free.And(no_saturation).And(acceptable_uncertainty)

    surface_reflectance = (
        image.select(["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])
        .multiply(0.0000275)
        .add(-0.2)
    )
    lst_k = image.select("ST_B10").multiply(0.00341802).add(149.0).rename("lst_k")
    lst_c = lst_k.subtract(273.15).rename("lst_c")
    ndvi = surface_reflectance.normalizedDifference(["SR_B5", "SR_B4"]).rename("ndvi")
    ndbi = surface_reflectance.normalizedDifference(["SR_B6", "SR_B5"]).rename("ndbi")
    albedo = (
        surface_reflectance.select("SR_B2").multiply(0.356)
        .add(surface_reflectance.select("SR_B4").multiply(0.130))
        .add(surface_reflectance.select("SR_B5").multiply(0.373))
        .add(surface_reflectance.select("SR_B6").multiply(0.085))
        .add(surface_reflectance.select("SR_B7").multiply(0.072))
        .subtract(0.0018)
        .rename("albedo_liang")
    )
    return ee.Image.cat([lst_k, lst_c, ndvi, ndbi, albedo]).updateMask(mask)


def build_summer_composite(
    area_of_interest: ee.Geometry,
    years: list[int] = [2021, 2022, 2023, 2024, 2025],
) -> ee.Image:
    """Build the eight-band 2021-2025 June-August median composite."""
    landsat_8 = ee.ImageCollection("LANDSAT/LC08/C02/T1_L2").filterBounds(
        area_of_interest
    )
    landsat_9 = ee.ImageCollection("LANDSAT/LC09/C02/T1_L2").filterBounds(
        area_of_interest
    )
    merged = landsat_8.merge(landsat_9)

    summer_collection = ee.ImageCollection([])
    for year in years:
        summer_collection = summer_collection.merge(
            merged.filterDate(f"{year}-06-01", f"{year}-09-01")
        )

    scaled = summer_collection.map(mask_and_scale_landsat_c2_l2)
    valid_count = (
        scaled.select("lst_c").count().toFloat().rename("lst_valid_obs_count")
    )
    qa_flag = valid_count.gte(5).toFloat().rename("lst_qa_valid_flag")

    return ee.Image.cat(
        [
            scaled.select("lst_k").median().rename("lst_median_k"),
            scaled.select("lst_c").median().rename("lst_median_c"),
            scaled.select("lst_c").reduce(ee.Reducer.stdDev()).rename("lst_std_c"),
            valid_count,
            qa_flag,
            scaled.select("ndvi").median().rename("ndvi_median"),
            scaled.select("ndbi").median().rename("ndbi_median"),
            scaled.select("albedo_liang").median().rename("albedo_liang"),
        ]
    ).toFloat()


def submit_exports() -> None:
    ee.Initialize(project=GEE_PROJECT)
    for city, configuration in CITY_GRIDS.items():
        xmin, ymin, xmax, ymax = configuration["bounds"]
        area_of_interest = ee.Geometry.Rectangle(
            [xmin, ymin, xmax, ymax],
            proj=configuration["epsg"],
            geodesic=False,
        )
        image = build_summer_composite(area_of_interest)
        task = ee.batch.Export.image.toDrive(
            image=image,
            description=f"heatshield_{city}_landsat_summer_2021_2025",
            folder="HeatShield_Turkiye_v1",
            fileNamePrefix=f"heatshield_{city}_landsat_summer_2021_2025",
            region=area_of_interest,
            crs=configuration["epsg"],
            scale=100,
            maxPixels=1e10,
        )
        task.start()
        print(f"Submitted GEE task for {city}: {task.id}")


if __name__ == "__main__":
    print("Reference script. Call submit_exports() in an authenticated GEE environment.")
