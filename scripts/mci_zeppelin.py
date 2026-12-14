#!/usr/bin/env python3
"""Acquire/normalize the public Bolin v1 archive without deriving MCI truth labels.

Dependencies: requests, numpy, pandas, xarray, h5netcdf, h5py.
The source archive is pinned by SHA256.  Never contacts ScienceBase.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr


URL = "https://bolin.su.se/data/uploads/karlsson-2021-1.zip"
ARCHIVE_SHA256 = "8d2e466cb20b289d7df8616dbf39f1cdea6bafa5356ae62fb0a26062956e6d99"
PART1_SHA256 = "094f68f71bd1da3f19c85a6cd883adb012c3206edc78c0dae7c56b86641d880a"
PART1 = "zeppelin-cloud-aerosol-1_part1.nc4"
LANDING_URL = "https://bolin.su.se/data/zeppelin-cloud-aerosol-1"
METADATA_URL = "https://doi.org/10.17043/zeppelin-cloud-aerosol-1"


class Anonymous(requests.auth.AuthBase):
    def __call__(self, request):
        request.headers.pop("Authorization", None)
        return request


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_metadata(value):
    """Preserve raw attributes in strict JSON, spelling non-finite metadata values."""
    if isinstance(value, dict):
        return {key: json_metadata(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [json_metadata(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value


def download_archive(archive: Path, *, get=None) -> dict:
    """One anonymous request to the source-declared URL, or fail with an audit record."""
    get = requests.get if get is None else get
    temporary = archive.with_suffix(".part")
    record = {
        "url": URL, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "status": "not_requested", "bytes": 0, "complete": False,
    }
    response = None
    try:
        response = get(URL, timeout=(10, 60), stream=True,
                       allow_redirects=False, auth=Anonymous())
        record.update(status_code=response.status_code, final_url=response.url)
        if response.status_code != 200:
            record["status"] = "source_unavailable"
            raise ValueError(f"Bolin source returned HTTP {response.status_code}; no retry")
        with temporary.open("wb") as target:
            for chunk in response.iter_content(1024 * 1024):
                record["bytes"] += len(chunk)
                if record["bytes"] > 40_000_000:
                    record["status"] = "size_limit"
                    raise ValueError("Source exceeds the pinned archive size allowance")
                target.write(chunk)
        record["sha256"] = sha256(temporary)
        if record["sha256"] != ARCHIVE_SHA256:
            record["status"] = "hash_mismatch"
            raise ValueError("Archive changed; review source version before proceeding")
        temporary.replace(archive)
        record.update(status="downloaded", complete=True)
        return record
    except requests.RequestException as error:
        record.update(status="request_failed", error=str(error))
        raise
    finally:
        temporary.unlink(missing_ok=True)
        if response is not None:
            response.close()
        (archive.parent / "zeppelin_reproduction_retrieval.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )


def acquire(out: Path, *, get=None) -> Path:
    archive = out / "zeppelin_bolin_data.zip"
    if not archive.exists():
        download_archive(archive, get=get)
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Local archive does not match the reviewed version")
    extracted = out / "zeppelin_bolin_data"
    extracted.mkdir(exist_ok=True)
    # Only four known flat archive members; never extract arbitrary ZIP paths.
    expected = {
        PART1, "zeppelin-cloud-aerosol-1_part1_header.txt",
        "zeppelin-cloud-aerosol-1_part2.nc4", "zeppelin-cloud-aerosol-1_part2_header.txt",
    }
    with zipfile.ZipFile(archive) as source:
        if set(source.namelist()) != expected or len(source.namelist()) != len(expected):
            raise ValueError("Unexpected archive members")
        for name in sorted(expected):
            (extracted / name).write_bytes(source.read(name))
    return extracted / PART1


def normalized_frame(data: xr.Dataset) -> pd.DataFrame:
    """Keep every scan and every unknown; summarize availability without inventing labels."""
    for name in ("time", "time_bounds"):
        if data[name].attrs.get("time_zone") != "UTC":
            raise ValueError(f"Source timezone is unresolved for {name}")
    expected_units = {
        "visibility_mean": "m", "visibility_max": "m", "temperature": "C",
        "wind_direction": "deg", "wind_speed": "m s-1", "updraft_velocity": "m s-1",
        "cloud_particle_size_distribution": "cm-3", "cloud_diameters": "m",
    }
    for name, unit in expected_units.items():
        if data[name].attrs.get("units") != unit:
            raise ValueError(f"Unreviewed units for {name}")
    # CF decoding uses each variable's own units origin, which differs for these two clocks.
    data = xr.decode_cf(data)
    if not np.issubdtype(data.time.dtype, np.datetime64):
        raise ValueError("Source time is not a decoded Gregorian timestamp")
    bounds = data.time_bounds
    if set(str(value) for value in data.boundaries.values) != {"left", "right"}:
        raise ValueError("Unrecognized time boundary labels")
    particles = data.cloud_particle_size_distribution.values
    table = pd.DataFrame({
        "time_utc": pd.to_datetime(data.time.values, utc=True),
        "interval_start_utc": pd.to_datetime(bounds.sel(boundaries="left").values, utc=True),
        "interval_end_utc": pd.to_datetime(bounds.sel(boundaries="right").values, utc=True),
        "source_cloud_flag": pd.array(data.cloud_flag.values, dtype="string"),
        "visibility_mean_m": data.visibility_mean.values,
        "visibility_max_m": data.visibility_max.values,
        "temperature_c": data.temperature.values,
        "wind_direction_deg": data.wind_direction.values,
        "wind_speed_ms": data.wind_speed.values,
        "updraft_velocity_ms": data.updraft_velocity.values,
        "fm120_finite_bins": np.isfinite(particles).sum(axis=1),
        "fm120_positive_bins": (np.isfinite(particles) & (particles > 0)).sum(axis=1),
    })
    table["interval_duration_s"] = (
        table.interval_end_utc - table.interval_start_utc
    ).dt.total_seconds()
    table["source_row_id"] = np.arange(len(table))
    if not table.time_utc.is_monotonic_increasing:
        raise ValueError("Source times are not ordered")
    if not table.interval_duration_s.between(300, 420).all():
        raise ValueError("Unexpected scan support")
    if (table.interval_start_utc.iloc[1:].to_numpy()
            < table.interval_end_utc.iloc[:-1].to_numpy()).any():
        raise ValueError("Overlapping source intervals")
    if not ((table.time_utc >= table.interval_start_utc)
            & (table.time_utc <= table.interval_end_utc)).all():
        raise ValueError("Source midpoint lies outside its time support")
    return table


def normalize(source: Path, out: Path) -> dict:
    if sha256(source) != PART1_SHA256:
        raise ValueError("Input is not the audited Bolin v1 part1 file")
    with xr.open_dataset(source, engine="h5netcdf", decode_cf=False) as data:
        metadata = {
            "source_file": source.name, "source_sha256": PART1_SHA256,
            "landing_url": LANDING_URL, "doi_url": METADATA_URL,
            "license": "CC BY 4.0", "license_source": LANDING_URL,
            "global_attributes": dict(data.attrs),
            "nonfinite_metadata_values_encoded_as_strings": True,
            "variables": {
                name: {"dimensions": list(variable.dims), "attributes": dict(variable.attrs)}
                for name, variable in data.variables.items()
            },
        }
        table = normalized_frame(data)
        negative_cells = int((data.cloud_particle_size_distribution.values < 0).sum())
    (out / "zeppelin_netcdf_metadata.json").write_text(
        json.dumps(json_metadata(metadata), indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    table.to_csv(
        out / "zeppelin_scan_observations.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0}, date_format="%Y-%m-%dT%H:%M:%SZ",
    )
    summary = summarize_frame(table, negative_cells=negative_cells)
    (out / "zeppelin_observation_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    table["month"] = table.time_utc.dt.strftime("%Y-%m")
    table["day"] = table.time_utc.dt.strftime("%Y-%m-%d")
    table.groupby(["month", "source_cloud_flag"], dropna=False).agg(
        rows=("time_utc", "size"), days=("day", "nunique"),
        hours=("interval_duration_s", lambda values: values.sum() / 3600),
        vismean_below1km=("visibility_mean_m", lambda values: (values < 1000).sum()),
        vismax_below1km=("visibility_max_m", lambda values: (values < 1000).sum()),
    ).to_csv(out / "zeppelin_scan_coverage.csv")
    return summary


def summarize_frame(table: pd.DataFrame, *, negative_cells: int = 0) -> dict:
    yes = table.source_cloud_flag.eq("yes").fillna(False)
    no = table.source_cloud_flag.eq("no").fillna(False)
    first = table.interval_start_utc.min()
    last = table.interval_end_utc.max()
    summary = {
        "source_rows": len(table),
        "valid_visibility_mean_rows": int(table.visibility_mean_m.notna().sum()),
        "valid_visibility_max_rows": int(table.visibility_max_m.notna().sum()),
        "valid_temperature_rows": int(table.temperature_c.notna().sum()),
        "interval_start_utc": first.isoformat(), "interval_end_utc": last.isoformat(),
        "calendar_days_with_observations": int(table.time_utc.dt.date.nunique()),
        "total_scan_hours": float(table.interval_duration_s.sum() / 3600),
        "fraction_of_full_calendar_interval_with_published_scans": float(
            table.interval_duration_s.sum() / (last - first).total_seconds()
        ),
        "cloud_yes_rows": int(yes.sum()), "cloud_no_rows": int(no.sum()),
        "cloud_unknown_rows": int((~(yes | no)).sum()),
        "cloud_yes_scan_hours": float(table.loc[yes, "interval_duration_s"].sum() / 3600),
        "cloud_no_scan_hours": float(table.loc[no, "interval_duration_s"].sum() / 3600),
        "strict_visible_below_1km_5min_rows": int((
            (table.visibility_max_m < 1000) & (table.interval_duration_s >= 300)
        ).sum()),
        "source_yes_but_visibility_max_not_below_1km_rows": int((
            yes & ~(table.visibility_max_m < 1000)
        ).sum()),
        "cloud_flag_no_first": table.loc[no, "time_utc"].min().isoformat() if no.any() else None,
        "cloud_flag_yes_first": table.loc[yes, "time_utc"].min().isoformat() if yes.any() else None,
        "fm120_any_finite_rows": int((table.fm120_finite_bins > 0).sum()),
        "fm120_any_positive_rows": int((table.fm120_positive_bins > 0).sum()),
        "fm120_valid_all_zero_rows": int((
            (table.fm120_finite_bins > 0) & (table.fm120_positive_bins == 0)
        ).sum()),
        "fm120_no_finite_rows": int((table.fm120_finite_bins == 0).sum()),
        "fm120_negative_cell_count": negative_cells,
        "warm_gt0_source_yes_rows": int((yes & (table.temperature_c > 0)).sum()),
        "warm_gt0_source_no_rows": int((no & (table.temperature_c > 0)).sum()),
        "subzero_or_zero_source_yes_rows": int((yes & (table.temperature_c <= 0)).sum()),
        "subzero_or_zero_source_no_rows": int((no & (table.temperature_c <= 0)).sum()),
        "no_instrument_status_series": True,
        "missing_is_clear": False,
        "external_model_validation_executed": False,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/mci_direct_validation"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Use an existing audited part1 NetCDF")
    mode.add_argument("--download", action="store_true", help="Acquire public pinned archive")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = acquire(args.out) if args.download else args.source
    result = normalize(source, args.out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
