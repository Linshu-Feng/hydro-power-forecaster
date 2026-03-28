"""Physical water-balance style daily inflow and storage-change proxies."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from hydro_forecast.era5_io import tp_to_daily_increment_m


def daylength_hours(lat_deg: float, day_of_year: np.ndarray) -> np.ndarray:
    """Approximate astronomical day length (hours) for PET (Hamon)."""
    lat = np.deg2rad(lat_deg)
    dec = 0.409 * np.sin(2 * np.pi * (day_of_year - 81) / 365.0)
    x = -np.tan(lat) * np.tan(dec)
    x = np.clip(x, -1.0, 1.0)
    omega = np.arccos(x)
    return 24.0 * omega / np.pi


def pet_hamon_mm_day(t2m_k: np.ndarray, lat_deg: float, day_of_year: np.ndarray) -> np.ndarray:
    """
    Hamon (1961) potential evaporation in mm/day (McMahon-style formulation).

    ``t2m_k`` — 2 m temperature (K).
    """
    t_c = np.clip(t2m_k - 273.15, -50.0, 50.0)
    dl = daylength_hours(lat_deg, day_of_year)
    term = np.maximum(t_c + 17.8, 0.0)
    pet = 0.0023 * dl * term * np.sqrt(term) * np.exp(0.054 * t_c)
    return np.maximum(pet, 0.0)


def natural_net_depth_m(
    tp_m: np.ndarray,
    t2m_k: np.ndarray,
    lat_deg: float,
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

    ``UP_AREA`` from HydroBASINS is used as catchment area. Missing area falls
    back to 100 km² for order-of-magnitude testing only.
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
