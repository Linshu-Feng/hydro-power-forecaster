"""Load ERA5 NetCDF grids; support split instant/accum files and disguised archives."""

from __future__ import annotations

import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import xarray as xr


def _normalize_time_seconds(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" not in ds.dims and "valid_time" not in ds.coords:
        return ds
    vt = ds["valid_time"]
    if np.issubdtype(vt.dtype, np.integer):
        ds = ds.assign_coords(
            valid_time=("valid_time", np.array(vt.values, dtype="datetime64[s]"))
        )
    return ds


def open_netcdf(path: Path | str, **kwargs) -> xr.Dataset:
    """Open a single NetCDF file with sensible defaults."""
    ds = xr.open_dataset(path, **kwargs)
    return _normalize_time_seconds(ds)


def open_disguised_zip_nc(
    archive: Path | str,
    prefer_suffix: tuple[str, ...] = (".nc", ".nc4", ".grb", ".grib", ".grib2"),
) -> xr.Dataset:
    """
    Open the first NetCDF/GRIB inside a `.zip` (or renamed extension) archive.

    CDS sometimes serves downloads as ZIP; users may rename to `.dat` to bypass
    strict filters — pass the real path; we sniff ZIP magic bytes.
    """
    path = Path(archive)
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("rb") as f:
        magic = f.read(4)
    if magic[:2] != b"PK":
        return open_netcdf(path)

    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        chosen = None
        for n in names:
            low = n.lower()
            if any(low.endswith(s) for s in prefer_suffix):
                chosen = n
                break
        if chosen is None:
            raise ValueError(f"No nc/grib file in {path}: {names[:5]}...")
        with zf.open(chosen) as inner:
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=Path(chosen).suffix, delete=False) as tmp:
                tmp.write(inner.read())
                tmp_path = tmp.name
        try:
            return open_netcdf(tmp_path)
        finally:
            Path(tmp_path).unlink(missing_ok=True)


def discover_era5_files(
    era5_dir: Path | str,
    glob_patterns: Iterable[str] = ("*.nc", "*.nc4"),
) -> list[Path]:
    root = Path(era5_dir)
    out: list[Path] = []
    for pat in glob_patterns:
        out.extend(sorted(root.glob(pat)))
    return sorted(set(out))


def load_era5_month_bundle(
    era5_dir: Path | str,
    year: int,
    month: int,
    tp_glob: str | None = None,
) -> xr.Dataset:
    """
    Merge temperature and precipitation from typical split ERA5 monthly exports.

    Expects at least one file with ``t2m`` and one with ``tp`` (or separate
    accum/instant downloads). Latitude/longitude grids must align.

    Files are merged in two stages so a generic ``data_stream*`` / ``*accum*``
    ``tp`` file is combined with ``era5_hydro_{year}_{month:02d}_*.nc`` without
    accidentally mixing in other months' NetCDF files in the same folder.
    """
    root = Path(era5_dir)
    if tp_glob is None:
        tp_glob = f"era5_hydro_{year}_{month:02d}_*.nc"
    primary = sorted(root.glob(tp_glob))
    if not primary:
        primary = sorted(root.glob("*.nc"))
    if not primary:
        raise FileNotFoundError(f"No NetCDF under {root} matching {tp_glob!r}")

    merged = xr.merge([open_netcdf(f) for f in primary], compat="override")
    merged = _normalize_time_seconds(merged)

    def _attach_tp() -> None:
        nonlocal merged
        if "tp" in merged:
            return
        for pat in ("data_stream*.nc", "*accum*.nc", "*.nc"):
            for f in sorted(root.glob(pat)):
                if f in primary:
                    continue
                ds = open_netcdf(f)
                if "tp" not in ds:
                    continue
                tp = ds["tp"]
                if (
                    "valid_time" in merged.dims
                    and "valid_time" in tp.dims
                    and tp.sizes["valid_time"] == merged.sizes["valid_time"]
                ):
                    tp = tp.assign_coords(valid_time=merged["valid_time"])
                merged = xr.merge([merged, tp.to_dataset(name="tp")], compat="override")
                merged = _normalize_time_seconds(merged)
                return

    _attach_tp()
    if "t2m" not in merged or "tp" not in merged:
        raise ValueError(
            "Merged ERA5 must contain both t2m and tp. "
            f"Found vars: {list(merged.data_vars)}. "
            "Add a matching accum/precipitation NetCDF for the same grid and period."
        )
    return merged


def geo_bounds_from_dataset(ds: xr.Dataset) -> tuple[float, float, float, float]:
    """Return ``lat_min, lat_max, lon_min, lon_max`` from ERA5-like grids."""
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    return float(np.min(lat)), float(np.max(lat)), float(np.min(lon)), float(np.max(lon))


def nearest_grid_timeseries(
    ds: xr.Dataset,
    lat: float,
    lon: float,
    vars_: tuple[str, ...] = ("t2m", "tp"),
) -> xr.Dataset:
    """Bilinear or nearest sampling at a point (uses xarray sel nearest)."""
    sub = ds
    if "latitude" in sub.dims or "latitude" in sub.coords:
        lat_name = "latitude"
        lon_name = "longitude"
    else:
        raise ValueError("Expected latitude/longitude coordinates")

    point = sub.sel(
        {lat_name: lat, lon_name: lon},
        method="nearest",
    )
    return point[list(vars_)]


def tp_to_daily_increment_m(tp: xr.DataArray) -> xr.DataArray:
    """
    ERA5 ``tp`` is often accumulated from forecast start — convert to daily increments
    per valid_time step when length > 1.
    """
    if tp.size <= 1 or "valid_time" not in tp.dims:
        return tp
    arr = tp.values.astype(float)
    inc = np.diff(arr, prepend=arr[0])
    inc = np.maximum(inc, 0.0)
    return xr.DataArray(
        inc,
        dims=tp.dims,
        coords=tp.coords,
        name="tp_daily_m",
        attrs={**tp.attrs, "long_name": "daily total precipitation (increment)", "units": "m"},
    )
