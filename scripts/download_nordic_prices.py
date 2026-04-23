"""Download Nordic/Baltic day-ahead prices in small batches to local data folder.

Usage:
    python scripts/download_nordic_prices.py --start 2022-01-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError

import pandas as pd

# Allow running as a script without package installation.
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hydro_forecast.energy_charts_prices import fetch_energy_charts_hourly_prices
from hydro_forecast.nordpool_zones import NORDIC_BALTIC_BIDDING_ZONES


def _parse_day(x: str) -> date:
    return datetime.fromisoformat(x[:10]).date()


def _iter_windows(start: date, end: date, window_days: int) -> Iterable[tuple[date, date]]:
    cur = start
    while cur <= end:
        win_end = min(end, cur + timedelta(days=window_days - 1))
        yield cur, win_end
        cur = win_end + timedelta(days=1)


def download_zone_prices(
    zone: str,
    start: date,
    end: date,
    output_dir: Path,
    *,
    batch_days: int = 14,
    timeout_s: int = 60,
    max_retries: int = 3,
    sleep_s: float = 0.4,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{zone}_hourly_prices.csv"
    all_parts: list[pd.DataFrame] = []
    zone_start = start

    if out_path.exists():
        prev = pd.read_csv(out_path, parse_dates=["time"])
        if not prev.empty and "time" in prev.columns:
            last_ts = pd.to_datetime(prev["time"], utc=True).max()
            zone_start = max(start, (last_ts + pd.Timedelta(days=1)).date())
            all_parts.append(prev)
            if zone_start > end:
                print(f"[{zone}] already complete in {out_path}")
                return out_path

    for d0, d1 in _iter_windows(zone_start, end, batch_days):
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                print(f"[{zone}] {d0} -> {d1} (attempt {attempt})")
                part = fetch_energy_charts_hourly_prices(zone, d0, d1, timeout_s=timeout_s)
                part["bidding_zone"] = zone
                all_parts.append(part)
                last_err = None
                break
            except HTTPError as e:
                last_err = e
                # API throttling: wait longer and retry.
                if e.code == 429:
                    wait_s = max(5.0, sleep_s * (4**attempt))
                    print(f"[{zone}] rate-limited (429), sleeping {wait_s:.1f}s")
                    time.sleep(wait_s)
                    continue
                time.sleep(min(2.0, sleep_s * attempt))
            except Exception as e:  # noqa: BLE001 - network retries
                last_err = e
                time.sleep(min(2.0, sleep_s * attempt))
        if last_err is not None:
            raise RuntimeError(f"Failed downloading {zone} {d0}..{d1}") from last_err
        time.sleep(sleep_s)

    if not all_parts:
        raise RuntimeError(f"No data downloaded for zone={zone}")

    df = (
        pd.concat(all_parts, ignore_index=True)
        .drop_duplicates(subset=["time", "bidding_zone"])
        .sort_values(["time", "bidding_zone"])
        .reset_index(drop=True)
    )
    df.to_csv(out_path, index=False)
    print(f"[{zone}] wrote {len(df):,} rows -> {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    p.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    p.add_argument(
        "--zones",
        nargs="*",
        default=list(NORDIC_BALTIC_BIDDING_ZONES),
        help="Bidding zones to fetch (default: all Nordic/Baltic zones)",
    )
    p.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "data" / "prices" / "nordic"),
        help="Folder for local CSV files (kept gitignored under data/)",
    )
    p.add_argument("--batch-days", type=int, default=14, help="Days per API batch request")
    p.add_argument("--timeout-s", type=int, default=60)
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--sleep-s", type=float, default=1.0)
    args = p.parse_args()

    start = _parse_day(args.start)
    end = _parse_day(args.end)
    if end < start:
        raise ValueError("end must be >= start")

    out_dir = Path(args.output_dir)
    for zone in args.zones:
        download_zone_prices(
            zone.strip().upper(),
            start,
            end,
            out_dir,
            batch_days=args.batch_days,
            timeout_s=args.timeout_s,
            max_retries=args.max_retries,
            sleep_s=args.sleep_s,
        )


if __name__ == "__main__":
    main()
