"""Sample HydroSHEDS DEM and flow direction at plant coordinates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.transform import rowcol, xy
from shapely.geometry import mapping

from hydro_forecast.config import HYD_DEM_TIF, HYD_DIR_TIF

# HydroSHEDS / ESRI D8: neighbour offset (row, col) from current cell to downstream cell
_D8_DR_DC = {
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
    64: (-1, 0),
    128: (-1, 1),
}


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


def clip_raster_to_polygon(
    tif_path: Path,
    polygon,
    *,
    filled: bool = True,
) -> tuple[np.ndarray, object]:
    """
    Crop a single-band GeoTIFF to a Shapely polygon; returns ``(data, transform)``.

    No-data pixels are set to NaN when possible.
    """
    with rasterio.open(tif_path) as src:
        out, tr = mask(src, [mapping(polygon)], crop=True, filled=filled)
        data = out[0].astype(float)
        nodata = src.nodata
        if nodata is not None:
            data = np.where(np.isclose(data, float(nodata)), np.nan, data)
    return data, tr


def trace_d8_downstream(
    lon: float,
    lat: float,
    dir_path: Path | None = None,
    *,
    max_steps: int = 3000,
) -> list[tuple[float, float]]:
    """
    Walk downstream along HydroSHEDS D8 from a seed point (lon, lat).

    Returns vertex coordinates along the approximate channel centreline (river trace).
    """
    dir_path = dir_path or HYD_DIR_TIF
    pts: list[tuple[float, float]] = []
    with rasterio.open(dir_path) as src:
        arr = src.read(1)
        h, w = arr.shape
        r, c = rowcol(src.transform, lon, lat)
        r = int(np.clip(r, 0, h - 1))
        c = int(np.clip(c, 0, w - 1))
        seen: set[tuple[int, int]] = set()
        for _ in range(max_steps):
            if (r, c) in seen:
                break
            seen.add((r, c))
            x, y = xy(src.transform, r, c, offset="center")
            pts.append((float(x), float(y)))
            d = int(arr[r, c])
            if d not in _D8_DR_DC:
                break
            dr, dc = _D8_DR_DC[d]
            r2, c2 = r + dr, c + dc
            if not (0 <= r2 < h and 0 <= c2 < w):
                break
            r, c = r2, c2
    return pts
