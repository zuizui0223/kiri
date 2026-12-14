"""Apply a frozen, outcome-independent MCI calendar to published Zeppelin scans.

Matching reads only timestamps and source row IDs. Labels are derived after a scan
has been selected; unknown outcomes never trigger selection of another scan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from kiri import mci


FROZEN_PROTOCOL_SHA256 = "563ef8e3d9c95d0c6682b93a07fe5e39d4a56febb4e4819771a97042a656ff0a"
LABEL_SCOPE = "published_source_screened_inlet_visibility_proxy"
REQUIRED_COLUMNS = {
    "source_row_id", "time_utc", "interval_start_utc", "interval_end_utc",
    "interval_duration_s", "source_cloud_flag", "visibility_mean_m", "visibility_max_m",
    "temperature_c",
}
DERIVED_COLUMNS = [
    "station_id", "region", "time", "slot", "latitude", "longitude", "elevation_m",
    "y", "y_strict", "label_reason", "label_reason_strict", "label_scope",
    "observed_temperature_c", "is_day", "offset_minutes", "absolute_offset_minutes",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_protocol(path: Path) -> dict:
    if sha256(path) != FROZEN_PROTOCOL_SHA256:
        raise ValueError("Protocol does not match the frozen external-evaluation protocol")
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_scans(scans: pd.DataFrame) -> pd.DataFrame:
    """Validate matching keys without filtering any row by observation outcome."""
    missing = REQUIRED_COLUMNS - set(scans)
    if missing:
        raise ValueError(f"Missing normalized source fields: {sorted(missing)}")
    collision = set(DERIVED_COLUMNS) & set(scans)
    if collision:
        raise ValueError(f"Source fields collide with derived fields: {sorted(collision)}")
    if scans.empty:
        raise ValueError("Source has no scans; release bounds cannot be established")
    scans = scans.copy().reset_index(drop=True)
    ids = pd.to_numeric(scans.source_row_id, errors="raise")
    if (not np.isfinite(ids.to_numpy(dtype=float)).all()
            or not ids.eq(np.floor(ids)).all() or (ids < 0).any()):
        raise ValueError("Source row IDs must be finite nonnegative integers")
    scans["source_row_id"] = ids.astype("int64")
    if scans.source_row_id.duplicated().any():
        raise ValueError("Duplicate source_row_id")
    for name in ("time_utc", "interval_start_utc", "interval_end_utc"):
        scans[name] = pd.to_datetime(scans[name], utc=True, errors="raise", format="mixed")
        if scans[name].isna().any():
            raise ValueError(f"Missing source timestamp in {name}")
    if scans.time_utc.duplicated().any():
        raise ValueError("Duplicate scan midpoint time")
    if scans.interval_start_utc.min() > scans.interval_end_utc.max():
        raise ValueError("Invalid published release bounds")
    return scans


def match_slots(scans: pd.DataFrame, slots: pd.DatetimeIndex, tolerance_minutes: float) -> pd.DataFrame:
    """Choose the nearest midpoint using only time, row ID, and release bounds.

    The input is a prepared scan table. Returned positions refer to that table.
    Outside-release and unmatched rows have no source position or observation time.
    """
    slots = pd.DatetimeIndex(slots)
    slots = slots.tz_localize("UTC") if slots.tz is None else slots.tz_convert("UTC")
    if slots.has_duplicates or slots.hasnans:
        raise ValueError("Target slots must be unique finite timestamps")
    if not np.isfinite(tolerance_minutes) or tolerance_minutes < 0:
        raise ValueError("Invalid matching tolerance")
    keys = scans[["time_utc", "source_row_id"]].copy()
    keys["source_position"] = np.arange(len(keys))
    keys = keys.sort_values(["time_utc", "source_row_id"], kind="stable").reset_index(drop=True)
    # Pandas may retain microsecond-resolution inputs. Timestamp.value is always
    # nanoseconds, so normalize the integer search keys before comparing offsets.
    times = pd.DatetimeIndex(keys.time_utc).as_unit("ns").asi8
    start = scans.interval_start_utc.min()
    end = scans.interval_end_utc.max()
    tolerance_ns = int(round(tolerance_minutes * 60 * 1e9))
    records = []
    for slot in slots:
        within_release = start <= slot <= end
        record = {
            "slot": slot, "within_release": bool(within_release),
            "status": "unmatched" if within_release else "outside_release",
            "source_position": pd.NA, "source_row_id": pd.NA,
            "time": pd.NaT, "offset_minutes": np.nan, "absolute_offset_minutes": np.nan,
        }
        if within_release:
            insertion = int(np.searchsorted(times, slot.value, side="left"))
            candidates = [index for index in (insertion - 1, insertion) if 0 <= index < len(times)]
            # Earlier midpoint wins an equal distance. The ID rule is explicit even
            # though duplicate midpoint times are rejected at the source boundary.
            nearest = min(candidates, key=lambda index: (
                abs(int(times[index]) - slot.value), int(times[index]),
                int(keys.source_row_id.iloc[index]),
            ))
            delta_ns = int(times[nearest]) - slot.value
            if abs(delta_ns) <= tolerance_ns:
                record.update(
                    status="matched", source_position=int(keys.source_position.iloc[nearest]),
                    source_row_id=int(keys.source_row_id.iloc[nearest]),
                    time=keys.time_utc.iloc[nearest], offset_minutes=delta_ns / 60e9,
                    absolute_offset_minutes=abs(delta_ns) / 60e9,
                )
        records.append(record)
    result = pd.DataFrame(records)
    result["source_position"] = result.source_position.astype("Int64")
    result["source_row_id"] = result.source_row_id.astype("Int64")
    result["time"] = pd.to_datetime(result.time, utc=True)
    return result


def finite_number(value) -> float:
    try:
        value = float(value)
    except (ValueError, TypeError):
        return np.nan
    return value if np.isfinite(value) else np.nan


def source_labels(scan: pd.Series, sampling: dict) -> dict:
    """Apply predeclared source semantics to an already selected scan."""
    duration = finite_number(scan.interval_duration_s)
    mean = finite_number(scan.visibility_mean_m)
    maximum = finite_number(scan.visibility_max_m)
    flag = scan.source_cloud_flag
    if not isinstance(flag, str) or flag not in {"yes", "no"}:
        reason = "unknown_source_flag"
    elif (not np.isfinite(duration)
          or not sampling["scan_min_duration_seconds"] <= duration <= sampling["scan_max_duration_seconds"]):
        reason = "invalid_scan_duration"
    elif not np.isfinite(mean) or mean < 0:
        reason = "missing_or_invalid_mean_visibility"
    elif (flag == "yes") != (mean < 1000):
        reason = "source_flag_mean_visibility_inconsistent"
    else:
        y = 1.0 if flag == "yes" else 0.0
        reason = "source_yes_visibility_consistent" if y else "source_no_visibility_consistent"
        strict = y
        strict_reason = reason
        if y and (not np.isfinite(maximum) or maximum < 0 or maximum >= 1000 or duration < 300):
            strict = np.nan
            strict_reason = "source_yes_max_visibility_ambiguous_or_missing"
        return {"y": y, "y_strict": strict, "label_reason": reason,
                "label_reason_strict": strict_reason, "label_scope": LABEL_SCOPE}
    return {"y": np.nan, "y_strict": np.nan, "label_reason": reason,
            "label_reason_strict": reason, "label_scope": LABEL_SCOPE}


def sample(scans: pd.DataFrame, protocol: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    scans = prepare_scans(scans)
    sampling = protocol["sampling"]
    if (sampling["calendar_function"] != "kiri.mci.slots"
            or not sampling["within_release_bounds_only"]
            or sampling["source_outcomes_used_for_matching"]):
        raise ValueError("Unsupported or outcome-dependent sampling protocol")
    years = sampling["years"]
    slots = mci.slots(years).tz_localize("UTC")
    coverage = match_slots(scans, slots, sampling["max_midpoint_offset_minutes"])
    site = protocol["site"]
    coverage["station_id"] = site["station_id"]
    coverage["region"] = site["region"]
    coverage["year"] = coverage.slot.dt.year
    coverage["y"] = np.nan
    coverage["y_strict"] = np.nan
    coverage["label_reason"] = coverage.status
    coverage["label_reason_strict"] = coverage.status
    observations = []
    for index, match in coverage.loc[coverage.status.eq("matched")].iterrows():
        source = scans.iloc[int(match.source_position)]
        labels = source_labels(source, sampling)
        row = source.to_dict()
        row.update({name: site[name] for name in (
            "station_id", "region", "latitude", "longitude", "elevation_m",
        )})
        row.update(labels)
        row.update(
            time=source.time_utc, slot=match.slot,
            observed_temperature_c=finite_number(source.temperature_c),
            is_day=bool(mci.solar_elevation(match.slot, site["longitude"], site["latitude"]) > 0),
            offset_minutes=float(match.offset_minutes),
            absolute_offset_minutes=float(match.absolute_offset_minutes),
        )
        observations.append(row)
        for name in ("y", "y_strict", "label_reason", "label_reason_strict"):
            coverage.at[index, name] = labels[name]
        coverage.at[index, "status"] = "known" if np.isfinite(labels["y"]) else "unknown"
    observations = pd.DataFrame(observations, columns=DERIVED_COLUMNS + list(scans.columns))
    coverage["outside_release"] = coverage.status.eq("outside_release")
    coverage["unmatched"] = coverage.status.eq("unmatched")
    coverage["known"] = coverage.status.eq("known")
    coverage["unknown"] = coverage.status.eq("unknown")
    coverage["matched"] = coverage.known | coverage.unknown
    coverage["positive"] = coverage.y.eq(1)
    coverage["known_strict"] = coverage.y_strict.notna()
    coverage["positive_strict"] = coverage.y_strict.eq(1)
    coverage["label_scope"] = LABEL_SCOPE
    coverage = coverage.drop(columns="source_position")

    def counts(group):
        return {
            "expected_slots": len(group), "full_range_slots": len(group),
            "within_release_slots": int(group.within_release.sum()),
            "outside_release_slots": int(group.outside_release.sum()),
            "unmatched_slots": int(group.unmatched.sum()),
            "matched_scans": int(group.matched.sum()),
            "known_labels": int(group.known.sum()),
            "unknown_matched_labels": int(group.unknown.sum()),
            "positive_labels": int(group.positive.sum()),
            "known_strict_labels": int(group.known_strict.sum()),
            "positive_strict_labels": int(group.positive_strict.sum()),
        }

    summary = {
        "status": "frozen_calendar_applied_to_published_screened_scan_support",
        "protocol_id": protocol["protocol_id"],
        "site": site,
        "source_doi": protocol["source"]["doi"],
        "source_archive_sha256_declared_by_protocol": protocol["source"]["archive_sha256"],
        "source_netcdf_sha256_declared_by_protocol": protocol["source"]["netcdf_sha256"],
        "source_hashes_rechecked_by_sampler": False,
        "input_scan_rows": len(scans),
        "release_start_utc": scans.interval_start_utc.min().isoformat(),
        "release_end_utc": scans.interval_end_utc.max().isoformat(),
        "release_bounds_are_not_continuous_instrument_uptime": True,
        "matching_uses_outcomes": False,
        "tie_rule": sampling["tie_rule"],
        "max_midpoint_offset_minutes": sampling["max_midpoint_offset_minutes"],
        "offset_minutes_definition": "scan midpoint minus nominal ERA5 slot; signed minutes",
        "day_night_time_reference": "nominal ERA5 slot using kiri.mci.solar_elevation > 0",
        "calendar_sha256": hashlib.sha256("\n".join(slots.strftime("%Y-%m-%dT%H:%M:%SZ")).encode()).hexdigest(),
        "full_calendar_truth": False, "forest_truth": False,
        "fm120_values_used_as_labels": False,
        "unmatched_is_unknown": True,
        "label_scope": LABEL_SCOPE,
        "strict_rule_reconstructs_original_1s_continuity": False,
        "external_model_evaluation_executed": False,
        "release_ready": False,
        **counts(coverage),
        "per_year": [
            {"year": int(year), "role": "primary" if year == protocol["primary_year"] else "secondary",
             **counts(group)}
            for year, group in coverage.groupby("year", sort=True)
        ],
    }
    return observations, coverage, summary


def run(scans_path: Path, protocol_path: Path, out: Path) -> dict:
    protocol = load_protocol(protocol_path)
    scans = pd.read_csv(scans_path, dtype={"source_cloud_flag": "string"}, low_memory=False)
    observations, coverage, summary = sample(scans, protocol)
    summary.update(
        protocol_path=str(protocol_path), protocol_sha256=sha256(protocol_path),
        normalized_input_path=str(scans_path), normalized_input_sha256=sha256(scans_path),
        sampler_code_sha256=sha256(Path(__file__)),
    )
    out.mkdir(parents=True, exist_ok=True)
    for frame, filename in (
        (observations, "observations.csv"), (coverage, "sampling_coverage.csv"),
        (pd.DataFrame(summary["per_year"]), "sampling_by_year.csv"),
    ):
        frame.to_csv(out / filename, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    summary["output_sha256"] = {
        name: sha256(out / name)
        for name in ("observations.csv", "sampling_coverage.csv", "sampling_by_year.csv")
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scans", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.scans, args.protocol, args.out), indent=2))


if __name__ == "__main__":
    main()
