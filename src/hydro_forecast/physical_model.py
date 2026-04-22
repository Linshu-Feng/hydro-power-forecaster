"""Physical water-balance style daily inflow and storage-change proxies."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry.base import BaseGeometry

from hydro_forecast.config import HYD_DEM_TIF
from hydro_forecast.era5_io import tp_to_daily_increment_m
from hydro_forecast.raster_sample import clip_raster_to_polygon


def daylength_hours(
    lat_deg: float | np.ndarray,
    day_of_year: np.ndarray | float | int,
) -> np.ndarray:
    """Approximate astronomical day length (hours) for PET (Hamon). Broadcasts ``lat_deg`` with ``day_of_year``."""
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    doy = np.asarray(day_of_year, dtype=float)
    dec = 0.409 * np.sin(2 * np.pi * (doy - 81.0) / 365.0)
    x = -np.tan(lat) * np.tan(dec)
    x = np.clip(x, -1.0, 1.0)
    omega = np.arccos(x)
    return 24.0 * omega / np.pi


def pet_hamon_mm_day(
    t2m_k: np.ndarray,
    lat_deg: float | np.ndarray,
    day_of_year: np.ndarray | float | int,
) -> np.ndarray:
    """
    Hamon (1961) potential evaporation in mm/day (McMahon-style formulation).

    ``t2m_k`` — 2 m temperature (K). ``lat_deg`` may be scalar or an array broadcastable with ``t2m_k``.
    ``day_of_year`` may be scalar or per-element like ``t2m_k``.
    """
    t2m_k = np.asarray(t2m_k, dtype=float)
    lat_deg = np.asarray(lat_deg, dtype=float)
    doy = np.asarray(day_of_year, dtype=float)
    t_c = np.clip(t2m_k - 273.15, -50.0, 50.0)
    dl = daylength_hours(lat_deg, doy)
    term = np.maximum(t_c + 17.8, 0.0)
    pet = 0.0023 * dl * term * np.sqrt(term) * np.exp(0.054 * t_c)
    return np.maximum(pet, 0.0)


def natural_net_depth_m(
    tp_m: np.ndarray,
    t2m_k: np.ndarray,
    lat_deg: float | np.ndarray,
    day_of_year: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return daily precipitation depth (m), PET depth (m), and P - PET (m).

    ``tp_m`` should already be per-day total depth (not multi-day accumulation).
    """
    pet_mm = pet_hamon_mm_day(t2m_k, lat_deg, day_of_year)
    pet_m = pet_mm * 1e-3
    net = tp_m - pet_m
    return tp_m, pet_m, net


def volume_from_depth_m(depth_m: np.ndarray, area_km2: float | np.ndarray) -> np.ndarray:
    """Convert depth (m) over catchment area (km²) to volume (m³)."""
    area = np.asarray(area_km2, dtype=float)
    return depth_m * (area * 1e6)


def timeseries_physical_inflow(
    point_ds: xr.Dataset,
    lat_deg: float,
    up_area_km2: float,
    *,
    use_tp_increment: bool = True,
) -> pd.DataFrame:
    """
    Build daily natural inflow proxy (m³) and components from ERA5 at one grid cell.

    Catchment area is passed in as ``up_area_km2`` (often HydroBASINS ``UP_AREA``).
    For area consistent with the ERA5 grid and basin polygon, use
    :func:`catchment_area_km2_from_era5_grid` / :func:`timeseries_physical_inflow_gridded`.
    Missing area falls back to 100 km² for order-of-magnitude testing only.
    """
    t2m = point_ds["t2m"].values.astype(float)
    tp = point_ds["tp"].values.astype(float)
    if use_tp_increment:
        tp_da = tp_to_daily_increment_m(point_ds["tp"])
        tp = tp_da.values.astype(float)
    times = point_ds["valid_time"].values
    if hasattr(times[0], "timetuple"):
        doy = np.array([t.timetuple().tm_yday for t in times])
    else:
        dt = pd.to_datetime(times)
        doy = dt.dayofyear.values
    tp_m, pet_m, net_m = natural_net_depth_m(tp, t2m, lat_deg, doy)
    area = float(up_area_km2) if np.isfinite(up_area_km2) else 100.0
    vol_nat = volume_from_depth_m(np.maximum(net_m, 0.0), area)
    vol_p = volume_from_depth_m(tp_m, area)
    vol_e = volume_from_depth_m(pet_m, area)
    return pd.DataFrame(
        {
            "time": times,
            "t2m_K": t2m,
            "tp_m": tp_m,
            "pet_m": pet_m,
            "p_minus_pet_m": net_m,
            "natural_inflow_m3": vol_nat,
            "precip_volume_m3": vol_p,
            "pet_volume_m3": vol_e,
        }
    )


def basin_polygon_area_km2(polygon: BaseGeometry, *, crs_equal_area: str = "EPSG:3035") -> float:
    """Upper-basin polygon area (km²) in an equal-area projection (EU LAEA default)."""
    s = gpd.GeoSeries([polygon], crs="EPSG:4326")
    return float(s.to_crs(crs_equal_area).area.iloc[0] / 1e6)


def era5_grid_cell_areas_km2(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """
    Spherical approximate area (km²) of each ERA5 cell at its centre.

    ``latitude`` and ``longitude`` are 1-D coordinate arrays (degrees). Returns
    ``(n_lat, n_lon)``, same layout as xarray variables with dimensions
    ``("latitude", "longitude")``.
    """
    lat, lon = _ensure_1d_lat_lon(
        np.asarray(latitude, dtype=float),
        np.asarray(longitude, dtype=float),
    )
    r_km = 6371.0
    if lat.size < 2 or lon.size < 2:
        dlat = 0.1
        dlon = 0.1
    else:
        dlat = float(np.median(np.abs(np.diff(np.sort(lat)))))
        dlon = float(np.median(np.abs(np.diff(np.sort(lon)))))
    dlat_r = np.deg2rad(abs(dlat))
    dlon_r = np.deg2rad(abs(dlon))
    col_area = (r_km**2) * dlat_r * dlon_r * np.cos(np.deg2rad(lat))
    return np.broadcast_to(col_area[:, np.newaxis], (lat.size, lon.size))


def _ensure_1d_lat_lon(latitude: np.ndarray, longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coerce ERA5 coordinates to 1-D; accept 2-D meshgrids (``ij`` or ``xy``) from notebooks."""
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    if lat.ndim == 1 and lon.ndim == 1:
        return lat, lon
    if lat.ndim == 2 and lon.ndim == 2 and lat.shape == lon.shape:
        candidates = (
            (lat[:, 0], lon[0, :]),  # meshgrid(lat, lon, indexing="ij") → (n_lat, n_lon)
            (lat[0, :], lon[:, 0]),  # meshgrid(lon, lat, indexing="xy") → (n_lon, n_lat)
        )
        for lat_1d, lon_1d in candidates:
            if (
                lat_1d.size >= 2
                and lon_1d.size >= 2
                and float(np.ptp(lat_1d)) > 1e-5
                and float(np.ptp(lon_1d)) > 1e-5
            ):
                return lat_1d, lon_1d
        raise ValueError("Could not derive 1-D lat/lon from 2-D grids (degenerate slice?)")
    raise ValueError("latitude and longitude must be 1-D or matching 2-D grids")


def basin_mask_era5_grid(polygon: BaseGeometry, latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Boolean mask (n_lat, n_lon): cell centre inside ``polygon`` (WGS84)."""
    lat, lon = _ensure_1d_lat_lon(latitude, longitude)
    # indexing="ij" with (lat, lon) → shape (n_lat, n_lon), matches xarray (latitude, longitude)
    lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
    pts = gpd.points_from_xy(lon2.ravel(), lat2.ravel())
    gpt = gpd.GeoDataFrame(geometry=pts, crs="EPSG:4326")
    inside = np.asarray(gpt.within(polygon).values, dtype=bool).reshape(lat2.shape)
    return inside


def catchment_area_km2_from_era5_grid(
    polygon: BaseGeometry,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Catchment area as the sum of ERA5 grid-cell areas whose centres lie in ``polygon``.

    Returns ``(area_km2, mask, cell_areas_km2)``.
    """
    lat1, lon1 = _ensure_1d_lat_lon(
        np.asarray(latitude, dtype=float),
        np.asarray(longitude, dtype=float),
    )
    mask = basin_mask_era5_grid(polygon, lat1, lon1)
    areas = era5_grid_cell_areas_km2(lat1, lon1)
    total = float(np.sum(areas[mask]))
    return total, mask, areas


def catchment_area_km2_from_dem(
    polygon: BaseGeometry,
    dem_path: Path | str | None = None,
) -> float:
    """
    Catchment area from HydroSHEDS (or other) DEM: valid clipped pixels × geographic pixel area.

    Uses polygon centroid latitude to convert degree pixel spacing to m² (approximate).
    """
    path = Path(dem_path or HYD_DEM_TIF)
    data, tr = clip_raster_to_polygon(path, polygon)
    if data.size == 0:
        return float("nan")
    valid = np.isfinite(data)
    if not np.any(valid):
        return float("nan")
    cent = polygon.centroid
    res_lon = abs(tr.a)
    res_lat = abs(tr.e)
    m_lon = 111_320.0 * np.cos(np.deg2rad(cent.y))
    m_lat = 111_320.0
    pixel_area_m2 = res_lon * m_lon * res_lat * m_lat
    return float(np.count_nonzero(valid) * pixel_area_m2 / 1e6)


def catchment_area_metrics_km2(
    polygon: BaseGeometry,
    era5_ds: xr.Dataset,
    *,
    dem_path: Path | str | None = None,
) -> dict[str, float]:
    """
    Compare upper-basin areas: polygon (equal-area), ERA5 cell union, DEM pixel count.

    ``era5_ds`` must expose ``latitude`` and ``longitude`` 1-D coords.
    """
    lat = np.asarray(era5_ds["latitude"].values, dtype=float)
    lon = np.asarray(era5_ds["longitude"].values, dtype=float)
    a_poly = basin_polygon_area_km2(polygon)
    a_era5, _, _ = catchment_area_km2_from_era5_grid(polygon, lat, lon)
    a_dem = catchment_area_km2_from_dem(polygon, dem_path)
    return {
        "polygon_equal_area_km2": a_poly,
        "era5_grid_cells_km2": a_era5,
        "dem_pixels_km2": a_dem,
    }


def snowmelt_depth_m_degree_day(
    t2m_k: np.ndarray,
    *,
    melt_mm_per_deg_day: float = 3.0,
    threshold_c: float = 0.0,
) -> np.ndarray:
    """Degree-day melt depth (m/day): ``melt_mm_per_deg_day`` × max(0, T − threshold)."""
    t_c = np.asarray(t2m_k, dtype=float) - 273.15
    mm = float(melt_mm_per_deg_day) * np.maximum(t_c - float(threshold_c), 0.0)
    return mm * 1e-3


def timeseries_physical_inflow_gridded(
    era5_ds: xr.Dataset,
    polygon: BaseGeometry,
    *,
    use_tp_increment: bool = True,
    pad_deg: float = 0.25,
    degree_day_melt_mm_per_c: float = 3.0,
    melt_threshold_c: float = 0.0,
    include_melt: bool = True,
) -> pd.DataFrame:
    """
    Basin daily fluxes from **ERA5 cells whose centres fall inside the upper-basin polygon**.

    Catchment area is the sum of spherical ERA5 cell areas over that mask (not tabular
    ``UP_AREA``). Optional **degree-day melt** adds warm-day water input. Reference
    ``polygon_area_km2`` is the shapely geometry area in EPSG:3035 for QC vs HydroBASINS.
    """
    lat_full, _ = _ensure_1d_lat_lon(
        np.asarray(era5_ds["latitude"].values, dtype=float),
        np.asarray(era5_ds["longitude"].values, dtype=float),
    )
    minx, miny, maxx, maxy = polygon.bounds
    lat_desc = lat_full[0] > lat_full[-1]
    if lat_desc:
        lat_slice = slice(maxy + pad_deg, miny - pad_deg)
    else:
        lat_slice = slice(miny - pad_deg, maxy + pad_deg)
    sub = era5_ds.sel(latitude=lat_slice, longitude=slice(minx - pad_deg, maxx + pad_deg))
    lat, lon = _ensure_1d_lat_lon(
        np.asarray(sub["latitude"].values, dtype=float),
        np.asarray(sub["longitude"].values, dtype=float),
    )
    mask = basin_mask_era5_grid(polygon, lat, lon)
    if not np.any(mask):
        raise ValueError("No ERA5 grid centres fall inside the basin polygon (check CRS overlap).")
    cell_km2 = era5_grid_cell_areas_km2(lat, lon)
    up_area_km2 = float(np.sum(cell_km2[mask]))
    area_m2 = cell_km2[mask] * 1e6
    w_mask = cell_km2[mask]
    w_sum = float(np.sum(w_mask))

    a_poly = basin_polygon_area_km2(polygon)

    t2m = sub["t2m"].transpose("valid_time", "latitude", "longitude")
    tp = sub["tp"].transpose("valid_time", "latitude", "longitude")
    if use_tp_increment:
        tp = tp_to_daily_increment_m(tp)
    times = sub["valid_time"].values
    n_t = int(t2m.sizes["valid_time"])

    lat_m = np.broadcast_to(lat[:, np.newaxis], mask.shape)

    vol_p = np.empty(n_t, dtype=float)
    vol_e = np.empty(n_t, dtype=float)
    vol_melt = np.zeros(n_t, dtype=float)
    vol_nat = np.empty(n_t, dtype=float)
    tp_mean = np.empty(n_t, dtype=float)
    t2m_mean = np.empty(n_t, dtype=float)

    for i in range(n_t):
        tt = np.asarray(t2m.isel(valid_time=i).values, dtype=float)
        pp = np.asarray(tp.isel(valid_time=i).values, dtype=float)
        ts = times[i]
        if hasattr(ts, "timetuple"):
            doy = int(ts.timetuple().tm_yday)
        else:
            doy = int(pd.Timestamp(ts).dayofyear)
        pet_mm = pet_hamon_mm_day(tt, lat_m, doy)
        pet = pet_mm * 1e-3
        melt = (
            snowmelt_depth_m_degree_day(
                tt,
                melt_mm_per_deg_day=degree_day_melt_mm_per_c,
                threshold_c=melt_threshold_c,
            )
            if include_melt
            else np.zeros_like(tt)
        )
        m = mask
        vol_p[i] = float(np.sum(pp[m] * area_m2))
        vol_e[i] = float(np.sum(pet[m] * area_m2))
        vol_melt[i] = float(np.sum(melt[m] * area_m2))
        net = pp + melt - pet
        vol_nat[i] = float(np.sum(np.maximum(net[m], 0.0) * area_m2))
        tp_mean[i] = float(np.sum(pp[m] * w_mask) / w_sum)
        t2m_mean[i] = float(np.sum(tt[m] * w_mask) / w_sum)

    return pd.DataFrame(
        {
            "time": times,
            "t2m_K": t2m_mean,
            "tp_m": tp_mean,
            "natural_inflow_m3": vol_nat,
            "precip_volume_m3": vol_p,
            "snowmelt_volume_m3": vol_melt,
            "pet_volume_m3": vol_e,
            "up_area_km2_era5": up_area_km2,
            "polygon_area_km2": a_poly,
        }
    )


def hydro_power_mw_from_daily_volume(
    volume_m3_per_day: np.ndarray,
    head_m: float,
    eta: float = 0.85,
) -> np.ndarray:
    """
    Rough average power (MW) if the daily water volume passed the turbines in 24 h.

    ``head_m`` can be ``dam_height_m`` from JRC when no better head is available.
    """
    q_m3s = np.asarray(volume_m3_per_day, dtype=float) / 86400.0
    return eta * 1000.0 * 9.81 * q_m3s * float(head_m) / 1e6


def pumped_storage_residual(
    df: pd.DataFrame,
    is_pumped: bool,
    pumping_mw: float,
) -> pd.Series:
    """
    Placeholder for pumped-storage *imports*: positive when pumping water uphill.

    Without operational data, we expose a deterministic prior proportional to
    nameplate pumping power (learned scale in ML). Returns zeros if not HPHS.
    """
    if not is_pumped or not pumping_mw or pumping_mw <= 0:
        return pd.Series(0.0, index=df.index)
    # Arbitrary small prior (MWh → m³ needs head; keep linear placeholder)
    scale = 100.0
    return pd.Series(float(pumping_mw) * scale, index=df.index)
