"""Sample HydroSHEDS DEM and flow direction at plant coordinates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import rowcol

from hydro_forecast.config import HYD_DEM_TIF, HYD_DIR_TIF


def _sample_band(
    tif_path: Path,
    lon: float,
    lat: float,
) -> tuple[float, int, int]:
    with rasterio.open(tif_path) as src:
        r, c = rowcol(src.transform, lon, lat)
        h, w = src.height, src.width
        r = int(np.clip(r, 0, h - 1))
        c = int(np.clip(c, 0, w - 1))
        val = float(src.read(1)[r, c])
        return val, r, c


def sample_dem_dir(
    lon: float,
    lat: float,
    dem_path: Path | None = None,
    dir_path: Path | None = None,
) -> dict:
    """
    Return elevation (m) and D8 flow direction code at nearest pixel.

    HydroSHEDS D8: 1=E,2=SE,4=S,8=SW,16=W,32=NW,64=N,128=NE (ESRI-style).
    """
    dem_path = dem_path or HYD_DEM_TIF
    dir_path = dir_path or HYD_DIR_TIF
    z, _, _ = _sample_band(dem_path, lon, lat)
    d8, _, _ = _sample_band(dir_path, lon, lat)
    return {"elevation_m": z, "d8_direction": int(d8)}
