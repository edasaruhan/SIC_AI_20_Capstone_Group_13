#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from heatshield_data.pipeline import (  # noqa: E402
    build_city_frame,
    filter_model_rows,
    summarize_quality,
    validate_source_consistency,
)
from heatshield_data.reporting import write_delivery_outputs  # noqa: E402


CITIES = ("diyarbakir", "sanliurfa", "eskisehir")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the HeatShield Türkiye 100 m model-ready dataset and QA/EDA outputs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "raw",
        help="Directory containing the collected raw city rasters.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "outputs" / "data_preparation",
        help="Destination for the dataset, QA tables and EDA figures.",
    )
    args = parser.parse_args()

    full_frames = []
    model_frames = []
    for city in CITIES:
        full = build_city_frame(args.raw_dir, city)
        validate_source_consistency(full)
        model = filter_model_rows(full)
        full_frames.append(full)
        model_frames.append(model)

    full_frame = pd.concat(full_frames, ignore_index=True)
    model_frame = pd.concat(model_frames, ignore_index=True)
    paths = write_delivery_outputs(full_frame, model_frame, args.output_dir)
    summary = summarize_quality(full_frame, model_frame)

    print(summary.to_string(index=False))
    print(f"\nModel-ready rows: {len(model_frame):,}")
    print(f"CSV: {paths['model_csv']}")
    print(f"Parquet: {paths['model_parquet']}")
    print(f"QA summary: {paths['qa_summary']}")
    print(f"EDA figures: {len(paths['figures'])}")


if __name__ == "__main__":
    main()
