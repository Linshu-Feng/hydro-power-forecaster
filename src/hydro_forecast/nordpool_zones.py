"""Map plant coordinates to Nord Pool day-ahead bidding zones (price areas).

Nord Pool defines one price per bidding area per hour (`Bidding areas | Nord Pool`):
Norway has five areas (NO1–NO5), Sweden four (SE1–SE4), Denmark two (DK1–DK2),
and Finland, Estonia, Latvia, and Lithuania each have a single area — **15 zones**
in the Nordic + Baltic footprint that matches ``NORD_POOL_COUNTRIES``.

Zone boundaries here are **approximate axis-aligned bounding boxes** aligned with
the Electricity Maps open zone configs (same bidding codes as ``api.energy-charts.info``). Points in overlapping rectangles are assigned to the
zone whose **center** is nearest. This is adequate for portfolio aggregation, not
for settlement or grid studies.
"""

from __future__ import annotations

from hydro_forecast.config import NORD_POOL_COUNTRIES

# (code, country, min_lon, min_lat, max_lon, max_lat, center_lon, center_lat)
# Boxes from electricitymaps/electricitymaps-contrib zone YAML ``bounding_box``.
_BIDDING_BOXES: tuple[tuple[str, str, float, float, float, float, float, float], ...] = (
    ("NO1", "NO", 8.109081090810946, 58.896402802482385, 12.872743374997839, 62.628666830837716, 10.436945085082657, 61.02281488314449),
    ("NO2", "NO", 5.167851678516797, 58.01771794304598, 10.481504815048169, 60.23017200279955, 7.826481495335166, 59.12044289080393),
    ("NO3", "NO", 4.915849158491596, 60.961455330441254, 12.925676145774485, 64.95274535156204, 8.682747834267172, 62.25785497399018),
    ("NO4", "NO", 11.561515615156168, 64.00790244344049, 31.07731077310774, 71.16078268093528, 19.203395969873394, 68.8673186911011),
    ("NO5", "NO", 4.926649266492689, 60.111501203936854, 9.60309603096033, 61.83870910704472, 7.598459867208756, 60.81134941964953),
    ("SE1", "SE", 15.37203343028456, 64.15555442943908, 24.161641616416176, 69.05991811650836, 19.789837583855636, 66.48761378536409),
    ("SE2", "SE", 11.9732519005652, 60.773964411045505, 21.00968239056497, 66.34475494001927, 16.187922232125675, 63.628415727059114),
    ("SE3", "SE", 11.118711187111899, 56.92056161758078, 19.373529599638907, 62.26429740073408, 15.211910518135229, 59.44008750997199),
    ("SE4", "SE", 12.352274438535977, 55.34588629391277, 17.199686739075773, 57.46626135885869, 14.569042728056864, 56.5010914354608),
    ("DK1", "DK", 8.09468094680949, 54.72973148656037, 11.143911439114419, 57.75153653611572, 9.326898339873598, 56.05430887934948),
    ("DK2", "DK", 10.96030960309605, 54.56229528970156, 15.15075150751511, 56.12868860354098, 12.689554961621594, 55.591969176610924),
    ("FI", "FI", 20.549205472874075, 59.81086473274276, 31.570515705157078, 70.07029756222104, 26.323970083708076, 64.96030393692205),
    ("EE", "EE", 21.86841868418685, 57.5154078686776, 28.18648186481866, 59.666325366613975, 25.56793173167626, 58.607463432264865),
    ("LV", "LV", 20.968409684096855, 55.666448848495435, 28.164881648816504, 58.074961256364304, 24.740841980259933, 56.78915450258365),
    ("LT", "LT", 21.054810548105507, 53.886181804295276, 26.800468004680056, 56.43923357829294, 23.779440339287618, 55.17010626832506),
)

NORDIC_BALTIC_BIDDING_ZONES: tuple[str, ...] = tuple(z[0] for z in _BIDDING_BOXES)


def _in_box(lon: float, lat: float, min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> bool:
    return min_lon <= lon <= max_lon and min_lat <= lat <= max_lat


def _dist2(lon: float, lat: float, cx: float, cy: float) -> float:
    dx, dy = lon - cx, lat - cy
    return dx * dx + dy * dy


def assign_nord_pool_bidding_zone(lon: float, lat: float, country_code: str) -> str | None:
    """
    Return bidding zone code (e.g. ``NO3``, ``SE1``, ``FI``) or None if outside known boxes.

    ``country_code`` must be ISO-3166-1 alpha-2 (uppercase). Only countries in
    ``NORD_POOL_COUNTRIES`` are considered.
    """
    cc = (country_code or "").strip().upper()
    if cc not in NORD_POOL_COUNTRIES:
        return None
    candidates = [z for z in _BIDDING_BOXES if z[1] == cc and _in_box(lon, lat, z[2], z[3], z[4], z[5])]
    if len(candidates) == 1:
        return candidates[0][0]
    if len(candidates) > 1:
        best = min(candidates, key=lambda z: _dist2(lon, lat, z[6], z[7]))
        return best[0]
    # Fallback: nearest zone center within the same country
    same_country = [z for z in _BIDDING_BOXES if z[1] == cc]
    if not same_country:
        return None
    best = min(same_country, key=lambda z: _dist2(lon, lat, z[6], z[7]))
    return best[0]


def assign_zones_to_plants(df, *, lon_col: str = "lon", lat_col: str = "lat", country_col: str = "country_code"):
    """Add ``bidding_zone`` column to a plant dataframe."""
    import pandas as pd

    out = df.copy()
    out["bidding_zone"] = [
        assign_nord_pool_bidding_zone(float(row[lon_col]), float(row[lat_col]), str(row[country_col]))
        for _, row in out.iterrows()
    ]
    return out
