"""Load ERA5 NetCDF grids; support split instant/accum files and disguised archives."""

from __future__ import annotations

import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import xarray as xr


def normalize_era5_variable_names(ds: xr.Dataset) -> xr.Dataset:
    """
    Map common ERA5 / ERA5-Land / GRIB spellings to ``t2m`` and ``tp`` for this project.

    Call after opening NetCDF/GRIB so ``load_era5_month_bundle`` can merge layers.
    """
    rename: dict[str, str] = {}
    if "t2m" not in ds.data_vars:
        for v in ds.data_vars:
            vl = str(v).lower()
            if vl in ("2t", "temperature_2m", "2m_temperature", "t2m"):
                rename[str(v)] = "t2m"
                break
    if "tp" not in ds.data_vars:
        for v in ds.data_vars:
            vl = str(v).lower()
            if vl in ("total_precipitation", "tp") or (
                "total" in vl and "precip" in vl
            ):
                rename[str(v)] = "tp"
                break
    if rename:
        ds = ds.rename(rename)
    return ds


def _ensure_valid_time_coord(ds: xr.Dataset) -> xr.Dataset:
    """CDS NetCDFs sometimes use ``time`` instead of ``valid_time`` for the forecast axis."""
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        return ds
    if "time" in ds.dims:
        return ds.rename({"time": "valid_time"})
    return ds


def _normalize_time_seconds(ds: xr.Dataset) -> xr.Dataset:
    if "valid_time" not in ds.dims and "valid_time" not in ds.coords:
        return ds
    vt = ds["valid_time"]
    if np.issubdtype(vt.dtype, np.integer):
        ds = ds.assign_coords(
            valid_time=("valid_time", np.array(vt.values, dtype="datetime64[s]"))
        )
    return ds


def _open_netcdf_dataset(path: Path | str, **kwargs) -> xr.Dataset:
    """Open a real NetCDF/GRIB on disk (not a ZIP) and apply ERA5 naming/time fixes."""
    ds = xr.open_dataset(path, **kwargs)
    ds = _ensure_valid_time_coord(ds)
    ds = normalize_era5_variable_names(ds)
    return _normalize_time_seconds(ds)


def open_netcdf(path: Path | str, **kwargs) -> xr.Dataset:
    """
    Open a single NetCDF file with sensible defaults.

    CDS sometimes returns a **ZIP** whose name ends in ``.nc``; if the file
    starts with the ZIP magic bytes ``PK``, we unpack and open the inner
    NetCDF/GRIB (same as :py:func:`open_disguised_zip_nc`).
    """
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
    if magic[:2] == b"PK":
        return open_disguised_zip_nc(path, **kwargs)
    return _open_netcdf_dataset(path, **kwargs)


def open_disguised_zip_nc(
    archive: Path | str,
    prefer_suffix: tuple[str, ...] = (".nc", ".nc4", ".grb", ".grib", ".grib2"),
    **kwargs,
) -> xr.Dataset:
    """
    Open NetCDF/GRIB file(s) inside a `.zip` (or renamed extension) archive.

    CDS often packs **several** inner files — e.g. ``...-instant.nc`` (2 m
    temperature) and ``...-accum.nc`` (total precipitation). Older code opened
    only the first ``.nc`` and dropped other variables.

    CDS sometimes serves downloads as ZIP; users may rename to `.dat` to bypass
    strict filters — pass the real path; we sniff ZIP magic bytes.
    """
    import tempfile

    path = Path(archive)
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open("rb") as f:
        magic = f.read(4)
    if magic[:2] != b"PK":
        return open_netcdf(path, **kwargs)

    with zipfile.ZipFile(path, "r") as zf:
        names = sorted(
            n
            for n in zf.namelist()
            if any(n.lower().endswith(s) for s in prefer_suffix)
        )
        if not names:
            raise ValueError(f"No nc/grib file in {path}: {zf.namelist()[:5]}...")
        tmp_paths: list[Path] = []
        try:
            parts: list[xr.Dataset] = []
            for chosen in names:
                with zf.open(chosen) as inner:
                    with tempfile.NamedTemporaryFile(
                        suffix=Path(chosen).suffix, delete=False
                    ) as tmp:
                        tmp.write(inner.read())
                        tmp_path = Path(tmp.name)
                tmp_paths.append(tmp_path)
                parts.append(_open_netcdf_dataset(tmp_path, **kwargs))
            if len(parts) == 1:
                return parts[0]
            return xr.merge(parts, compat="minimal")
        finally:
            for tp in tmp_paths:
                tp.unlink(missing_ok=True)


def discover_era5_files(
    era5_dir: Path | str,
    glob_patterns: Iterable[str] = ("*.nc", "*.nc4"),
) -> list[Path]:
    root = Path(era5_dir)
    out: list[Path] = []
    for pat in glob_patterns:
        out.extend(sorted(root.glob(pat)))
    return sorted(set(out))


def _prep_era5_ds(ds: xr.Dataset) -> xr.Dataset:
    ds = _ensure_valid_time_coord(ds)
    return _normalize_time_seconds(normalize_era5_variable_names(ds))


def _spatial_grid_key(ds: xr.Dataset) -> tuple:
    """
    Fingerprint lat/lon so we only merge or concat files from the **same** CDS grid.

    Mixed folders (e.g. full domain vs a small test extract) previously produced
    invalid concatenations and ``64 vs 13`` latitude errors.
    """
    ds = _prep_era5_ds(ds)
    lat = np.asarray(ds["latitude"].values, dtype=float)
    lon = np.asarray(ds["longitude"].values, dtype=float)
    return (
        lat.size,
        lon.size,
        round(float(lat[0]), 5),
        round(float(lat[-1]), 5),
        round(float(lon[0]), 5),
        round(float(lon[-1]), 5),
    )


def _group_by_spatial_grid(datasets: Sequence[xr.Dataset]) -> dict[tuple, list[xr.Dataset]]:
    groups: dict[tuple, list[xr.Dataset]] = {}
    for ds in datasets:
        groups.setdefault(_spatial_grid_key(ds), []).append(ds)
    return groups


def _concat_per_grid(
    datasets: Sequence[xr.Dataset],
) -> list[xr.Dataset]:
    """One dataset per distinct grid, concatenated along ``valid_time`` within each grid."""
    groups = _group_by_spatial_grid(datasets)
    chunks: list[xr.Dataset] = []
    for _k in sorted(groups.keys()):
        g = groups[_k]
        chunks.append(
            xr.concat(g, dim="valid_time", combine_attrs="drop", coords="minimal")
            if len(g) > 1
            else g[0]
        )
    return chunks


def _pick_largest_grid(chunks: list[xr.Dataset], context: str) -> xr.Dataset:
    if len(chunks) == 1:
        return chunks[0]
    best = max(
        chunks,
        key=lambda ds: ds.sizes.get("latitude", 0) * ds.sizes.get("longitude", 0),
    )
    warnings.warn(
        f"Multiple spatial grids in {context}; using the largest "
        f"({best.sizes.get('latitude')}×{best.sizes.get('longitude')} cells). "
        "Keep only NetCDFs from one CDS request to avoid ambiguity.",
        UserWarning,
        stacklevel=3,
    )
    return best


def _merge_split_t2m_tp(t2m_m: xr.Dataset, tp_m: xr.Dataset) -> xr.Dataset:
    """
    Merge split t2m-only and tp-only datasets on **overlapping** ``valid_time`` values.

    Uses explicit time intersection so minor dtype differences do not drop all steps
    (``xr.merge(..., join=\"inner\")`` alone can yield zero length if coords differ).
    """
    t2m_m = _prep_era5_ds(t2m_m)
    tp_m = _prep_era5_ds(tp_m)
    if _spatial_grid_key(t2m_m) != _spatial_grid_key(tp_m):
        raise ValueError(
            "t2m and tp grids still differ after pairing — internal error. "
            f"t2m key {_spatial_grid_key(t2m_m)!r}, tp key {_spatial_grid_key(tp_m)!r}."
        )

    vt1 = np.asarray(t2m_m["valid_time"].values, dtype="datetime64[ns]")
    vt2 = np.asarray(tp_m["valid_time"].values, dtype="datetime64[ns]")
    common = np.intersect1d(vt1, vt2)
    if common.size == 0:
        raise ValueError(
            "t2m and tp have no overlapping valid_time after normalizing dtypes. "
            f"t2m: {pd.Timestamp(vt1.min())} … {pd.Timestamp(vt1.max())} ({vt1.size} steps); "
            f"tp: {pd.Timestamp(vt2.min())} … {pd.Timestamp(vt2.max())} ({vt2.size} steps). "
            "Download both variables for the same period, or remove mismatched month files."
        )
    t2m_s = t2m_m.sel(valid_time=np.array(common))
    tp_s = tp_m.sel(valid_time=np.array(common))
    merged = xr.merge([t2m_s, tp_s], compat="override")
    return merged


def _merge_opened_era5_parts(
    opened: Sequence[xr.Dataset],
    *,
    allow_t2m_only: bool = False,
) -> xr.Dataset:
    """Combine already-opened ERA5 datasets (concat along time and/or merge split vars)."""
    both = [ds for ds in opened if "t2m" in ds.data_vars and "tp" in ds.data_vars]
    t2m_only = [ds for ds in opened if "t2m" in ds.data_vars and "tp" not in ds.data_vars]
    tp_only = [ds for ds in opened if "tp" in ds.data_vars and "t2m" not in ds.data_vars]

    if both:
        chunks = _concat_per_grid(both)
        merged = _pick_largest_grid(chunks, "files with both t2m and tp")
    elif t2m_only and tp_only:
        tg = _group_by_spatial_grid(t2m_only)
        pg = _group_by_spatial_grid(tp_only)
        common = sorted(set(tg) & set(pg))
        if not common:

            def _grid_sizes(g: dict[tuple, list]) -> str:
                return ", ".join(f"{k[0]}×{k[1]} (lat×lon cells)" for k in sorted(g))

            raise ValueError(
                "No matching spatial grid between t2m-only and tp-only files. "
                f"t2m: [{_grid_sizes(tg)}]; tp: [{_grid_sizes(pg)}]. "
                "Request both variables for the same CDS area and resolution, and remove "
                "leftover NetCDFs from a different grid or product."
            )
        merged_chunks: list[xr.Dataset] = []
        for k in common:
            t2m_m = (
                xr.concat(tg[k], dim="valid_time", combine_attrs="drop", coords="minimal")
                if len(tg[k]) > 1
                else tg[k][0]
            )
            tp_m = (
                xr.concat(pg[k], dim="valid_time", combine_attrs="drop", coords="minimal")
                if len(pg[k]) > 1
                else pg[k][0]
            )
            merged_chunks.append(_merge_split_t2m_tp(t2m_m, tp_m))
        orphan_t2m = set(tg) - set(common)
        orphan_tp = set(pg) - set(common)
        if orphan_t2m:
            warnings.warn(
                "Skipping t2m files with no tp on the same grid (sizes "
                + ", ".join(f"{k[0]}×{k[1]}" for k in sorted(orphan_t2m))
                + ").",
                UserWarning,
                stacklevel=2,
            )
        if orphan_tp:
            warnings.warn(
                "Skipping tp files with no t2m on the same grid (sizes "
                + ", ".join(f"{k[0]}×{k[1]}" for k in sorted(orphan_tp))
                + ").",
                UserWarning,
                stacklevel=2,
            )
        merged = _pick_largest_grid(merged_chunks, "merged t2m+tp pairs")
    elif t2m_only:
        if not allow_t2m_only:
            raise ValueError(
                "Found only t2m in the NetCDF files (no tp). Add precipitation NetCDFs "
                "for the same grid/period, or check that exclude_names= is not skipping "
                "your only tp file. See scripts/download_era5_cds.py (both variables). "
                "Pass allow_t2m_only=True only for debugging."
            )
        chunks = _concat_per_grid(t2m_only)
        merged = _pick_largest_grid(chunks, "t2m-only files")
    elif tp_only:
        raise ValueError(
            "Found only total precipitation files (no t2m). Add temperature NetCDF(s)."
        )
    else:
        raise ValueError("No t2m or tp in the opened datasets.")

    if "valid_time" in merged.dims:
        merged = merged.sortby("valid_time")
    return _normalize_time_seconds(merged)


def _load_era5_manual_concat_merge(files: Sequence[Path]) -> xr.Dataset:
    """Fallback when automatic multi-file open cannot combine files."""
    return _merge_opened_era5_parts([open_netcdf(f) for f in files])


def netcdf_dir_to_t2m_tp_dataframes(
    era5_dir: Path | str,
    *,
    pattern: str = "*.nc",
    exclude_names: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Open each NetCDF under ``era5_dir`` **independently** and return two long-format tables.

    Unlike :func:`load_era5_all_netcdfs`, this does **not** require matching lat/lon grids
    between temperature and precipitation files. Use it when split downloads have
    different resolutions (e.g. 64×102 vs 13×21 cells).

    Each row includes ``source_file``, ``n_lat``, and ``n_lon`` so you can filter to one
    grid. ``t2m_c`` is 2 m temperature in °C when ``t2m`` is present.

    Returns
    -------
    df_t2m, df_tp
        Empty DataFrame if no file contains that variable.
    """
    root = Path(era5_dir)
    skip = set(exclude_names or ())
    files = sorted(f for f in root.glob(pattern) if f.is_file() and f.name not in skip)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {root}")

    parts_t2m: list[pd.DataFrame] = []
    parts_tp: list[pd.DataFrame] = []
    for f in files:
        try:
            ds = open_netcdf(f)
        except Exception as e:
            warnings.warn(f"Skipping {f.name}: {e}", UserWarning, stacklevel=2)
            continue
        ds = _prep_era5_ds(ds)
        nlat = int(ds.sizes.get("latitude", 0))
        nlon = int(ds.sizes.get("longitude", 0))
        if "t2m" in ds.data_vars:
            d = ds["t2m"].to_dataframe(name="t2m").reset_index()
            d["source_file"] = f.name
            d["n_lat"] = nlat
            d["n_lon"] = nlon
            d["t2m_c"] = d["t2m"] - 273.15
            parts_t2m.append(d)
        if "tp" in ds.data_vars:
            d = ds["tp"].to_dataframe(name="tp").reset_index()
            d["source_file"] = f.name
            d["n_lat"] = nlat
            d["n_lon"] = nlon
            parts_tp.append(d)

    df_t2m = pd.concat(parts_t2m, ignore_index=True) if parts_t2m else pd.DataFrame()
    df_tp = pd.concat(parts_tp, ignore_index=True) if parts_tp else pd.DataFrame()
    return df_t2m, df_tp


def load_era5_all_netcdfs(
    era5_dir: Path | str,
    *,
    pattern: str = "*.nc",
    exclude_names: Iterable[str] | None = None,
    allow_t2m_only: bool = False,
) -> xr.Dataset:
    """
    Open **all** NetCDF files under ``era5_dir`` and combine them into one dataset.

    - Files that already contain both ``t2m`` and ``tp`` are concatenated along
      ``valid_time`` (e.g. one combined monthly file per month).
    - If downloads are **split** (only ``t2m`` in some files, only ``tp`` in others —
      common for CDS), each group is concatenated in time, then merged on
      ``valid_time`` (inner join).

    ``open_netcdf`` treats ZIP archives named ``*.nc`` like normal NetCDF (CDS quirk).

    Parameters
    ----------
    pattern
        Glob under ``era5_dir`` (default ``*.nc``).
    exclude_names
        Basenames to skip (e.g. old sample files on a different grid).
    allow_t2m_only
        If True, allow a dataset with only ``t2m`` (for debugging). The physical model
        still needs ``tp`` — download matching precipitation or set ``LOAD_ALL_ERA5_NC``
        to False and use ``load_era5_month_bundle``.
    """
    root = Path(era5_dir)
    skip = set(exclude_names or ())
    files = sorted(f for f in root.glob(pattern) if f.is_file() and f.name not in skip)
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {root}")

    # Open each path with ``open_netcdf`` (handles ZIP-as-.nc from CDS), then concat/merge.
    opened = [open_netcdf(f) for f in files]
    ds = _merge_opened_era5_parts(opened, allow_t2m_only=allow_t2m_only)
    ds = _prep_era5_ds(ds)
    if not allow_t2m_only and ("t2m" not in ds.data_vars or "tp" not in ds.data_vars):
        raise ValueError(
            "Combined dataset must contain both t2m and tp. "
            f"Vars: {list(ds.data_vars)}. Files: {[f.name for f in files]}"
        )
    return ds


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
        mm = f"{month:02d}"
        primary = sorted(root.glob(f"cds_*_{year}_{mm}.nc"))
        if not primary:
            primary = sorted(root.glob(f"era5_hydro_{year}_{mm}_*.nc"))
        if not primary:
            primary = sorted(root.glob(f"*_{year}_{mm}*.nc"))
        if not primary:
            primary = sorted(root.glob("*.nc"))
        tp_glob = f"cds_*_{year}_{mm}.nc | era5_hydro_* | *_{year}_{mm}*.nc"
    else:
        primary = sorted(root.glob(tp_glob))
        if not primary:
            raise FileNotFoundError(f"No NetCDF under {root} matching {tp_glob!r}")
    if not primary:
        raise FileNotFoundError(f"No NetCDF under {root} (tried {tp_glob!r})")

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


def geo_bounds_from_dataset(
    ds: xr.Dataset,
    *,
    extent: str = "centers",
) -> tuple[float, float, float, float]:
    """
    Return ``lat_min, lat_max, lon_min, lon_max`` from ERA5-like grids.

    Parameters
    ----------
    extent
        ``centers`` (default): min/max of coordinate **cell centres** (what NetCDF stores).
        ``cell_edges``: approximate **outer pixel edges** (centres ± half a grid step) so
        map overlays match the raster footprint; still geographic WGS84, not a new CRS.
    """
    lat = np.asarray(ds["latitude"].values, dtype=float)
    lon = np.asarray(ds["longitude"].values, dtype=float)
    lat_min, lat_max = float(np.min(lat)), float(np.max(lat))
    lon_min, lon_max = float(np.min(lon)), float(np.max(lon))
    if extent == "centers":
        return lat_min, lat_max, lon_min, lon_max
    if extent == "cell_edges":
        if lat.size > 1:
            dlat = float(np.mean(np.abs(np.diff(np.sort(lat)))))
        else:
            dlat = 0.25
        if lon.size > 1:
            dlon = float(np.mean(np.abs(np.diff(np.sort(lon)))))
        else:
            dlon = 0.25
        return (
            lat_min - dlat / 2.0,
            lat_max + dlat / 2.0,
            lon_min - dlon / 2.0,
            lon_max + dlon / 2.0,
        )
    raise ValueError("extent must be 'centers' or 'cell_edges'")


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


def era5_snapshot_day_to_dataframe(
    ds: xr.Dataset,
    day: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Collapse ERA5 to **one calendar day** on the lat/lon grid and return a long-form
    table with columns ``lon``, ``lat``, ``t2m`` (K), ``tp`` (m/day total), ``time``.

    For multiple ``valid_time`` steps on the same calendar day (subdaily), ``t2m`` is
    the mean and ``tp`` uses :func:`tp_to_daily_increment_m` per step, then summed.
    If ``tp`` is absent from ``ds``, the ``tp`` column is omitted.
    """
    tname = "valid_time"
    if tname not in ds.dims and tname not in ds.coords:
        raise ValueError("Expected valid_time in ERA5 dataset")
    times = pd.to_datetime(ds[tname].values)
    if day is None:
        day_ts = times[0].normalize()
    else:
        day_ts = pd.Timestamp(day).normalize()
    mask = times.normalize() == day_ts
    if not np.any(mask):
        raise ValueError(
            f"No valid_time on calendar day {day_ts.date()}. "
            f"Range: {times.min()} … {times.max()}"
        )
    sub = ds.isel({tname: np.where(mask)[0]})
    nstep = int(sub.sizes.get(tname, 1))

    t2m_da = sub["t2m"]
    if nstep > 1:
        t2m_day = t2m_da.mean(dim=tname)
    else:
        t2m_day = t2m_da.squeeze(drop=True)
    if "latitude" in t2m_day.dims and "longitude" in t2m_day.dims:
        t2m_day = t2m_day.transpose("latitude", "longitude")

    if "tp" in sub.data_vars:
        tp_da = sub["tp"]
        if nstep > 1:
            tp_inc = tp_to_daily_increment_m(tp_da)
            tp_day = tp_inc.sum(dim=tname)
        else:
            tp_day = tp_da.squeeze(drop=True)
        if "latitude" in tp_day.dims and "longitude" in tp_day.dims:
            tp_day = tp_day.transpose("latitude", "longitude")
    else:
        tp_day = None

    lat = np.asarray(ds["latitude"].values, dtype=float)
    lon = np.asarray(ds["longitude"].values, dtype=float)
    lon2, lat2 = np.meshgrid(lon, lat)
    t2m_arr = np.asarray(t2m_day.values, dtype=float)
    nlon, nlat = len(lon), len(lat)
    if t2m_arr.shape != (nlat, nlon):
        t2m_arr = t2m_arr.reshape(nlat, nlon)
    out: dict[str, np.ndarray] = {
        "lon": lon2.ravel(),
        "lat": lat2.ravel(),
        "t2m": t2m_arr.ravel(),
    }
    if tp_day is not None:
        tp_arr = np.asarray(tp_day.values, dtype=float)
        if tp_arr.shape != (nlat, nlon):
            tp_arr = tp_arr.reshape(nlat, nlon)
        out["tp"] = tp_arr.ravel()
    df = pd.DataFrame(out)
    df["time"] = day_ts
    return df, day_ts


def tp_to_daily_increment_m(tp: xr.DataArray) -> xr.DataArray:
    """
    ERA5 ``tp`` is often accumulated from forecast start — convert to daily increments
    per valid_time step when length > 1.

    Differences are taken along ``valid_time`` (supports multi-dimensional lat/lon grids).
    """
    if tp.size <= 1 or "valid_time" not in tp.dims:
        return tp
    arr = tp.values.astype(float)
    axis = tp.dims.index("valid_time")
    prepend = np.take(arr, [0], axis=axis)
    inc = np.diff(arr, axis=axis, prepend=prepend)
    inc = np.maximum(inc, 0.0)
    return xr.DataArray(
        inc,
        dims=tp.dims,
        coords=tp.coords,
        name="tp_daily_m",
        attrs={**tp.attrs, "long_name": "daily total precipitation (increment)", "units": "m"},
    )
