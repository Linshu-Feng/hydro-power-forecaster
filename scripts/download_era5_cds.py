#!/usr/bin/env python3
"""
Download ERA5 or ERA5-Land from the Copernicus CDS for the project bounding box.

ERA5 single levels: ~0.25° × 0.25° (31 km).
ERA5-Land: ~0.1° × 0.1° (9 km) — higher resolution, hourly, larger files.

Requires: pip install cdsapi
Configure ~/.cdsapirc (see https://cds.climate.copernicus.eu/api-how-to)
and accept the dataset terms on the CDS website before the first retrieve.
"""

from __future__ import annotations

import argparse
import calendar
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hydro_forecast.config import ERA5_DIR, cds_area_nwse, ERA5_GRID_STEP_DEG  # noqa: E402


def _days_in_month(year: int, month: int) -> list[str]:
    _, n = calendar.monthrange(year, month)
    return [f"{d:02d}" for d in range(1, n + 1)]


def main() -> None:
    p = argparse.ArgumentParser(description="CDS ERA5 / ERA5-Land download")
    p.add_argument(
        "--product",
        choices=("era5-land", "era5"),
        default="era5-land",
        help="era5-land: ~9 km (0.1°). era5: ~31 km (0.25°).",
    )
    p.add_argument("--year", type=int, default=2023)
    p.add_argument("--month", type=int, default=1)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: data/era5 under project root",
    )
    p.add_argument(
        "--pad-cells",
        type=int,
        default=1,
        help="Expand W/S/E/N by this many grid steps before CDS request (default 1).",
    )
    p.add_argument(
        "--grid-step",
        type=float,
        default=None,
        help=f"Grid step in degrees (default: ERA5_GRID_STEP_DEG={ERA5_GRID_STEP_DEG}; use 0.25 for ERA5 single levels).",
    )
    args = p.parse_args()

    try:
        import cdsapi
    except ImportError:
        print("Install: pip install cdsapi", file=sys.stderr)
        sys.exit(1)

    out_dir = args.output_dir or ERA5_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    area = cds_area_nwse(
        pad_cells=args.pad_cells,
        grid_step_deg=args.grid_step,
    )
    days = _days_in_month(args.year, args.month)
    times = [f"{h:02d}:00" for h in range(0, 24)]
    y = str(args.year)
    m = f"{args.month:02d}"

    c = cdsapi.Client()

    if args.product == "era5-land":
        dataset = "reanalysis-era5-land"
        request: dict = {
            "variable": ["2m_temperature", "total_precipitation"],
            "year": y,
            "month": m,
            "day": days,
            "time": times,
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": area,
        }
    else:
        dataset = "reanalysis-era5-single-levels"
        request = {
            "product_type": "reanalysis",
            "variable": ["2m_temperature", "total_precipitation"],
            "year": y,
            "month": m,
            "day": days,
            "time": times,
            "format": "netcdf",
            "area": area,
        }

    target = out_dir / f"cds_{args.product}_{y}_{m}.nc"
    print(f"Dataset: {dataset}")
    print(f"Target:  {target}")
    print(f"area [N, W, S, E] = {area}  (pad_cells={args.pad_cells}, grid_step={args.grid_step or ERA5_GRID_STEP_DEG})")
    print("Requesting (this can take a long time and large disk space)...")
    c.retrieve(dataset, request, str(target))
    print("Done.")


if __name__ == "__main__":
    main()
