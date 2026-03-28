"""Paths and Nord Pool country codes (Nord Pool / Baltic bidding zone scope)."""

from pathlib import Path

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
