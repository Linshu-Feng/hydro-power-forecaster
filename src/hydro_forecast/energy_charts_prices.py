"""Day-ahead wholesale prices from the Energy Charts public API (Fraunhofer ISE).

Uses ``https://api.energy-charts.info/price`` with bidding zone codes (``bzn``)
that match Nord Pool areas (e.g. ``NO1``, ``SE3``, ``FI``). See API license
string in responses for terms of use.

This is a convenience fetcher when Nord Pool's own API is subscription-only.
"""

from __future__ import annotations

import json
import ssl
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta

import certifi
import pandas as pd


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def fetch_energy_charts_hourly_prices(
    bzn: str,
    start: str | date | datetime,
    end: str | date | datetime,
    *,
    timeout_s: int = 60,
) -> pd.DataFrame:
    """
    Hourly day-ahead prices for bidding zone ``bzn``.

    Parameters
    ----------
    start, end
        Inclusive calendar range as ``YYYY-MM-DD`` or date objects. The API
        returns UTC timestamps; we keep them as UTC-aware datetimes.
    """
    if isinstance(start, (date, datetime)):
        start_s = start.isoformat()[:10]
    else:
        start_s = str(start)[:10]
    if isinstance(end, (date, datetime)):
        end_s = end.isoformat()[:10]
    else:
        end_s = str(end)[:10]

    q = urllib.parse.urlencode({"bzn": bzn, "start": start_s, "end": end_s})
    url = f"https://api.energy-charts.info/price?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "hydro-power-forecaster/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s, context=_ssl_context()) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    if "unix_seconds" not in payload or "price" not in payload:
        raise ValueError(f"Unexpected API response keys: {payload.keys()}")
    ts = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True)
    df = pd.DataFrame({"time": ts, "price_eur_per_mwh": payload["price"]})
    unit = payload.get("unit")
    if unit and "MWh" not in str(unit):
        pass # still treat as EUR/MWh per API contract for these zones
    return df


def daily_mean_price_eur_mwh(
    bzn: str,
    start: str | date | datetime,
    end: str | date | datetime,
    *,
    timeout_s: int = 60,
) -> pd.Series:
    """Mean of hourly day-ahead prices per calendar day (UTC date)."""
    h = fetch_energy_charts_hourly_prices(bzn, start, end, timeout_s=timeout_s)
    h["day"] = h["time"].dt.floor("D")
    return h.groupby("day")["price_eur_per_mwh"].mean()


def fetch_prices_chunked(
    bzn: str,
    start: str | date | datetime,
    end: str | date | datetime,
    *,
    chunk_days: int = 120,
    timeout_s: int = 60,
) -> pd.DataFrame:
    """Hourly prices over long ranges (API may limit single-call span)."""
    if isinstance(start, str):
        d0 = datetime.fromisoformat(start[:10]).date()
    elif isinstance(start, datetime):
        d0 = start.date()
    else:
        d0 = start
    if isinstance(end, str):
        d1 = datetime.fromisoformat(end[:10]).date()
    elif isinstance(end, datetime):
        d1 = end.date()
    else:
        d1 = end
    parts: list[pd.DataFrame] = []
    cur = d0
    while cur <= d1:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), d1)
        parts.append(fetch_energy_charts_hourly_prices(bzn, cur, chunk_end, timeout_s=timeout_s))
        cur = chunk_end + timedelta(days=1)
    out = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["time"]).sort_values("time")
    return out.reset_index(drop=True)
