"""Paths and Nord Pool country codes (Nord Pool / Baltic bidding zone scope)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
JRC_CSV = DATA_DIR / "jrc-hydro-power-plant-database.csv"
HYBAS_DIR = DATA_DIR / "hybas_eu_lev01-12_v1c"
HYD_DEM_TIF = DATA_DIR / "hyd_eu_dem_15s" / "hyd_eu_dem_15s.tif"
HYD_DIR_TIF = DATA_DIR / "hyd_eu_dir_15s" / "hyd_eu_dir_15s.tif"
ERA5_DIR = DATA_DIR / "era5"
PROCESSED_DIR = DATA_DIR / "processed"

# ISO 3166-1 alpha-2 for Nord Pool market area (Nordic + Baltic)
NORD_POOL_COUNTRIES = frozenset({"NO", "SE", "FI", "DK", "EE", "LV", "LT"})

# HydroBASINS level used for catchment ID and UP_AREA (balance detail vs speed)
DEFAULT_HYBAS_LEVEL = 7

# ERA5 download bounding box: (west, south, east, north) in degrees **WGS84 / EPSG:4326**
# (same as ERA5 NetCDF ``latitude`` / ``longitude`` — there is no separate projection).
ERA5_BOUNDS_WSEN: tuple[float, float, float, float] = (
    0.098009,
    52.797866,
    32.706416,
    72.773547,
)

# Native spacing for ERA5-Land (~0.1°); use 0.25 for standard ERA5 single levels.
ERA5_GRID_STEP_DEG: float = 0.1


def cds_area_nwse(
    bounds_wsen: Optional[tuple[float, float, float, float]] = None,
    *,
    pad_cells: int = 1,
    grid_step_deg: Optional[float] = None,
) -> list[float]:
    """
    CDS ``area`` parameter: ``[North, West, South, East]`` in degrees (WGS84).

    ``bounds_wsen`` is ``(west, south, east, north)`` (min lon, min lat, max lon, max lat).

    ECMWF subsets on a **regular lat/lon grid**: output coordinates are **cell centres**.
    The min/max lon/lat in the file are the outermost centres, so they sit **inside**
    your requested rectangle and can miss a thin strip along basins. Use
    ``pad_cells`` to expand the request by ``pad_cells * grid_step_deg`` on each side
    so at least one extra ring of grid points lies outside the study extent.
    """
    w, s, e, n = bounds_wsen or ERA5_BOUNDS_WSEN
    step = float(grid_step_deg if grid_step_deg is not None else ERA5_GRID_STEP_DEG)
    pad = pad_cells * step
    w -= pad
    s -= pad
    e += pad
    n += pad
    return [float(n), float(w), float(s), float(e)]
