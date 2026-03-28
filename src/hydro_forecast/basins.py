"""Assign HydroBASINS polygons to plant locations."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from hydro_forecast.config import DEFAULT_HYBAS_LEVEL, HYBAS_DIR


def hybas_shapefile_path(level: int = DEFAULT_HYBAS_LEVEL) -> Path:
    return HYBAS_DIR / f"hybas_eu_lev{level:02d}_v1c.shp"


def load_hybas_gdf(level: int = DEFAULT_HYBAS_LEVEL) -> gpd.GeoDataFrame:
    path = hybas_shapefile_path(level)
    gdf = gpd.read_file(path)
    if gdf.crs is None:
        gdf.set_crs(4326, inplace=True)
    return gdf


def spatial_join_basins(
    plants: pd.DataFrame,
    lat_col: str = "lat",
    lon_col: str = "lon",
    id_col: str = "id",
    level: int = DEFAULT_HYBAS_LEVEL,
) -> gpd.GeoDataFrame:
    """
    Attach HYBAS_ID, UP_AREA (km²), SUB_AREA, NEXT_DOWN, MAIN_BAS to each plant.
    Plants outside the shapefile extent get NaN basin fields.
    """
    hybas = load_hybas_gdf(level)
    keep = [
        c
        for c in (
            "HYBAS_ID",
            "NEXT_DOWN",
            "NEXT_SINK",
            "MAIN_BAS",
            "SUB_AREA",
            "UP_AREA",
            "PFAF_ID",
            "DIST_MAIN",
        )
        if c in hybas.columns
    ]
    hybas = hybas[keep + ["geometry"]]

    pts = gpd.GeoDataFrame(
        plants,
        geometry=[Point(xy) for xy in zip(plants[lon_col], plants[lat_col])],
        crs="EPSG:4326",
    )
    joined = pts.sjoin(hybas, how="left", predicate="within")
    if "index_right" in joined.columns:
        joined = joined.drop(columns=["index_right"])
    if "SUB_AREA" in joined.columns:
        joined = joined.sort_values("SUB_AREA", ascending=False)
    joined = joined.drop_duplicates(subset=[id_col], keep="first")
    return joined


def basin_adjacency_next_down(level: int = DEFAULT_HYBAS_LEVEL) -> pd.DataFrame:
    """Edge list HYBAS_ID -> NEXT_DOWN for graph models (exclude self/sinks)."""
    hybas = load_hybas_gdf(level)
    e = hybas[["HYBAS_ID", "NEXT_DOWN"]].dropna()
    e = e.loc[e["HYBAS_ID"] != e["NEXT_DOWN"]]
    e = e.loc[e["NEXT_DOWN"] > 0]
    return e.reset_index(drop=True)
