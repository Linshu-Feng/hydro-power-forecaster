"""Load JRC hydro database and filter to Nord Pool countries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hydro_forecast.config import JRC_CSV, NORD_POOL_COUNTRIES


def load_jrc_database(csv_path: Path | None = None) -> pd.DataFrame:
    path = csv_path or JRC_CSV
    df = pd.read_csv(path, dtype={"country_code": str})
    return df


def filter_nord_pool(df: pd.DataFrame) -> pd.DataFrame:
    """Keep plants whose ``country_code`` is in the Nord Pool list."""
    cc = df["country_code"].str.upper().str.strip()
    return df.loc[cc.isin(NORD_POOL_COUNTRIES)].copy()


def add_pumped_storage_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Tag pumped hydro using JRC ``type`` and ``pumping_MW``."""
    out = df.copy()
    out["pumping_MW"] = pd.to_numeric(out.get("pumping_MW"), errors="coerce")
    out["is_hphs"] = out.get("type", "").astype(str).str.upper().eq("HPHS")
    out["has_pumping_capacity"] = (out["pumping_MW"].fillna(0) > 0) | out["is_hphs"]
    return out


def nordic_plants_enriched(csv_path: Path | None = None) -> pd.DataFrame:
    df = load_jrc_database(csv_path)
    df = filter_nord_pool(df)
    df = add_pumped_storage_flags(df)
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    return df.dropna(subset=["lat", "lon"])


def filter_bbox(
    df: pd.DataFrame,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> pd.DataFrame:
    """Restrict plants to a lat/lon box (e.g. match downloaded ERA5 extent)."""
    m = (
        df["lat"].between(lat_min, lat_max)
        & df["lon"].between(lon_min, lon_max)
    )
    return df.loc[m].copy()
