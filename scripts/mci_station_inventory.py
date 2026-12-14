"""Acquire full NOAA station records and audit MCI calibration-label support.

Example:
  python -m scripts.mci_station_inventory --years 1995 2015 \
      --max-stations-per-region 3 --out results/mci_calibration/observations

The default emits observations near every three-hour UTC target, preserving
original `time` and nominal `slot`. ERA5 should join to `slot`. Optional
--timestamps CSV (a `slot` or `time` column) restricts observations.csv only;
coverage.csv always audits the entire requested calendar. Forecast, special
event (SPECI), daily and monthly reports are not treated as regular observations.

Output is a support audit of a fog proxy, not a cloud-immersion climatology or
proof of 90 m accuracy. The plan is written before station weather is read.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import pathlib

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from kiri.mci_observations import (
    FORMAT_URL, GLOBAL_HOURLY_BASE, HISTORY_URL, LABEL_SCOPE, QC_PASS, QC_STRICT,
    build_coverage, empty_observations, normalise_observations,
    select_station_candidates,
)


DEFAULT_REGIONS = pathlib.Path(__file__).resolve().parents[1] / "config" / "mci_calibration_regions.json"


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _session():
    session = requests.Session()
    retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "KIRI-MCI-observation-support-audit/1.0"
    return session


def _csv_bytes(data, required):
    if data.lstrip().startswith((b"<", b"<!")):
        raise ValueError("HTML/XML response is not a Global Hourly CSV")
    frame = pd.read_csv(io.BytesIO(data), dtype=str, low_memory=False)
    if not set(required) <= set(frame):
        raise ValueError("CSV schema mismatch: missing " + ", ".join(sorted(set(required) - set(frame))))
    return frame


def _fetch_csv(url, cache_path, required):
    """Validate source schema before caching; record content hashes and source URL."""
    cache_path = pathlib.Path(cache_path)
    sidecar = cache_path.with_suffix(cache_path.suffix + ".metadata.json")
    if cache_path.exists():
        payload = cache_path.read_bytes()
        frame = _csv_bytes(payload, required)
        provenance = json.loads(sidecar.read_text()) if sidecar.exists() else dict(url=url)
        if provenance.get("url") != url:
            raise ValueError("cached file URL differs from requested source")
        checksum = hashlib.sha256(payload).hexdigest()
        if provenance.get("sha256") and provenance["sha256"] != checksum:
            raise ValueError("cached CSV content hash differs from its provenance")
        provenance.update(sha256=checksum, bytes=len(payload), from_cache=True)
        return frame, provenance
    with _session() as session:
        response = session.get(url, timeout=(10, 45))
        response.raise_for_status()
        if response.status_code == 206:
            raise ValueError("partial HTTP response cannot establish full station-year coverage")
        payload = response.content
        frame = _csv_bytes(payload, required)
        provenance = dict(url=url, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                          retrieved_utc=datetime.now(timezone.utc).isoformat(), from_cache=False,
                          etag=response.headers.get("ETag"), last_modified=response.headers.get("Last-Modified"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(cache_path.suffix + ".partial")
    temporary.write_bytes(payload)
    temporary.replace(cache_path)
    _write_json(sidecar, provenance)
    return frame, provenance


def _station_year(station, year, cache_dir, strict_qc, tolerance):
    station_id = station["station_id"]
    key = f"{year}/{station_id}.csv"
    ledger = dict(station_id=station_id, station_name=station["station_name"], region=station["region"],
                  region_role=station["region_role"], station_group=station["station_group"], year=year, source_key=key)
    if pd.Timestamp(station["end"]) < pd.Timestamp(year, 1, 1) or pd.Timestamp(station["begin"]) > pd.Timestamp(year, 12, 31):
        ledger.update(status="outside_metadata_period", error="No metadata overlap; no replacement station selected")
        return empty_observations(), ledger
    try:
        raw, provenance = _fetch_csv(GLOBAL_HOURLY_BASE + "/" + key, pathlib.Path(cache_dir) / key,
                                     {"STATION", "DATE", "REPORT_TYPE"})
        observations, audit = normalise_observations(raw, region=station["region"], years=[year],
            station_metadata=station, source_key=key, accepted_qc=QC_STRICT if strict_qc else QC_PASS,
            max_offset_minutes=tolerance)
        ledger.update(audit)
        ledger["available_fields"] = json.dumps(audit["available_fields"])
        ledger.update({k: provenance.get(k) for k in ("url", "sha256", "bytes", "retrieved_utc", "from_cache")})
        ledger["status"] = "ok" if len(observations) else "no_routine_target_records"
        return observations, ledger
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else None
        ledger.update(status="not_found" if status == 404 else "download_failed",
                      http_status=status, error=str(error))
    except (requests.RequestException, ValueError, OSError, pd.errors.ParserError) as error:
        ledger.update(status="download_or_parse_failed", error=type(error).__name__ + ": " + str(error))
    return empty_observations(), ledger


def _requested_slots(path):
    frame = pd.read_csv(path, dtype=str)
    column = "slot" if "slot" in frame else "time" if "time" in frame else None
    if column is None:
        raise ValueError("timestamps CSV must have a slot or time column")
    slots = pd.DatetimeIndex(pd.to_datetime(frame[column], utc=True, errors="raise", format="mixed")).unique().sort_values()
    if not np.all((slots.hour % 3 == 0) & (slots.minute == 0) & (slots.second == 0)):
        raise ValueError("requested timestamps must be exact three-hour UTC targets")
    return slots


def load_frozen_plan(path):
    """Reuse selected identities without looking at the new years' weather.

    A station outside its archived metadata period remains selected and receives
    an explicit unavailable ledger record; it is never replaced by a more
    convenient station. Report-level coordinates still come from each source.
    """
    path = pathlib.Path(path)
    payload = path.read_bytes()
    original = json.loads(payload)
    selected = pd.DataFrame(original["selected_stations"])
    required = {"station_id", "station_name", "region", "region_role", "station_group",
                "latitude", "longitude", "elevation_m", "begin", "end"}
    if not required <= set(selected) or not len(selected):
        raise ValueError("frozen station plan has missing station metadata")
    selected["station_id"] = selected.station_id.astype(str)
    if selected.station_id.duplicated().any() or not selected.station_id.str.fullmatch(r"\d{11}").all():
        raise ValueError("frozen station identifiers must be unique eleven-digit strings")
    selected["selected"] = True
    selected["selection_reason"] = "reused_frozen_phase_c_identity_no_reselection"
    regions = original["regions"]
    provenance = dict(original.get("history", {}), frozen_plan_path=str(path),
                      frozen_plan_sha256=hashlib.sha256(payload).hexdigest(),
                      frozen_selection_years=original.get("years"))
    return selected, regions, provenance, original


def run(args):
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = pathlib.Path(args.cache) if args.cache else out / "cache"
    years = sorted(set(args.years))
    if not years or min(years) < 1901 or max(years) > 2025:
        raise ValueError("choose explicit ISD archive years from 1901 to 2025")
    config_path = pathlib.Path(args.regions)
    config = json.loads(config_path.read_text())
    required_history = {"USAF", "WBAN", "STATION NAME", "LAT", "LON", "ELEV(M)", "BEGIN", "END"}
    if getattr(args, "frozen_plan", None):
        if args.history_csv:
            raise ValueError("frozen-plan and history-csv are mutually exclusive")
        selected, region_inventory, history_provenance, original = load_frozen_plan(args.frozen_plan)
        config = original["region_config"]
        candidates = selected.copy()
        config_sha256 = original["region_config_sha256"]
    elif args.history_csv:
        path = pathlib.Path(args.history_csv)
        payload = path.read_bytes()
        history = _csv_bytes(payload, required_history)
        history_provenance = dict(url="local_metadata_snapshot", path=str(path.resolve()),
                                  sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload))
    else:
        history, history_provenance = _fetch_csv(HISTORY_URL, cache / "isd-history.csv", required_history)
    if not getattr(args, "frozen_plan", None):
        candidates, region_inventory = select_station_candidates(history, config["regions"], years,
                                                                  args.max_stations_per_region)
        selected = candidates.loc[candidates.selected].copy()
        config_sha256 = hashlib.sha256(config_path.read_bytes()).hexdigest()
    candidates.to_csv(out / "candidate_stations.csv", index=False)
    selected.to_csv(out / "selected_stations.csv", index=False)
    plan = dict(status="metadata_frozen_before_weather_read", years=years,
                max_stations_per_region=args.max_stations_per_region,
                region_config_sha256=config_sha256,
                region_config=config, history=history_provenance,
                routine_report_types=["FM-12", "FM-15"], interval_hours=3,
                max_time_offset_minutes=args.max_offset_minutes,
                accepted_qc=sorted(QC_STRICT if args.strict_qc else QC_PASS),
                selection=("reuse_frozen_plan_identifiers_no_reselection" if getattr(args, "frozen_plan", None)
                           else "metadata_overlap_years_then_record_span_then_station_id_no_weather_selection"),
                colocated_group_note="Within 2 km and 100 m elevation, one identifier selected; groups are conservative aliases, not independently verified station histories",
                target=LABEL_SCOPE, regions=region_inventory, selected_stations=selected.to_dict("records"),
                sources=[HISTORY_URL, GLOBAL_HOURLY_BASE, FORMAT_URL],
                year_boundary_note="Each year is read from its own source file; a report just before Jan 1 in a non-requested prior-year file is not imported")
    _write_json(out / "plan.json", plan)
    print(json.dumps({"stage": "metadata_plan", "selected_stations": len(selected), "station_years": len(selected) * len(years),
                      "unsupported_regions": [r["region"] for r in region_inventory if not r["metadata_candidates"]]}), flush=True)
    frames, ledger = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_station_year, station, year, cache, args.strict_qc, args.max_offset_minutes)
                   for station in selected.to_dict("records") for year in years]
        for future in as_completed(futures):
            observations, item = future.result()
            if len(observations):
                frames.append(observations)
            ledger.append(item)
            print(json.dumps({key: item.get(key) for key in ("station_id", "region", "year", "status", "routine_target_rows", "labelled_rows", "positive_rows", "unknown_rows")}), flush=True)
    ledger_frame = pd.DataFrame(ledger)
    if len(ledger_frame):
        ledger_frame = ledger_frame.sort_values(["region", "station_id", "year"])
    ledger_frame.to_csv(out / "download_ledger.csv", index=False)
    observations = pd.concat(frames, ignore_index=True) if frames else empty_observations()
    if len(observations):
        observations = observations.sort_values(["region", "station_id", "slot"]).reset_index(drop=True)
        if observations.duplicated(["station_id", "slot"]).any():
            raise ValueError("station belongs to overlapping regions or station-year targets were duplicated")
    coverage = build_coverage(observations, selected, years)
    coverage.to_csv(out / "coverage.csv", index=False)
    if len(observations):
        reasons = observations.assign(year=observations.slot.dt.year).groupby(
            ["region", "region_role", "year", "label_reason"], as_index=False).size().rename(columns={"size": "observations"})
    else:
        reasons = pd.DataFrame(columns=["region", "region_role", "year", "label_reason", "observations"])
    reasons.to_csv(out / "label_reason_counts.csv", index=False)
    for region in region_inventory:
        rows = observations.loc[observations.region == region["region"]]
        region.update(observed_stations=int(rows.station_id.nunique()), routine_target_rows=int(len(rows)),
                      labelled_rows=int(rows.y.notna().sum()), positive_rows=int((rows.y == 1).sum()),
                      negative_rows=int((rows.y == 0).sum()), unknown_rows=int(rows.y.isna().sum()))
        if region["metadata_candidates"]:
            region["status"] = ("unsupported_no_routine_records" if not len(rows) else
                                "unsupported_no_usable_fog_labels" if not rows.y.notna().any() else
                                "single_class_proxy_labels" if rows.y.dropna().nunique() < 2 else
                                "fog_proxy_support_available_unvalidated")
    emitted = observations
    requested_slots = None
    if args.timestamps:
        requested_slots = _requested_slots(args.timestamps)
        emitted = observations.loc[observations.slot.isin(requested_slots)].copy()
    emitted.to_csv(out / "observations.csv", index=False)
    summary = dict(status="observation_support_audit_not_calibrated_product", years=years,
                   label_scope=LABEL_SCOPE,
                   positive_definition="QC-accepted current local MW42-49 or AW30/32-35 with visibility <1000 m; rain does not exclude a fog-positive",
                   negative_definition="QC-accepted explicit non-ambiguous weather with visibility >=1000 m; not proof of droplet absence",
                   missing_weather_is_unknown=True,
                   frequency_note="Fractions among labelled records are conditional. Missing observations and unknown labels remain in coverage denominators and worst-case bounds.",
                   coverage_time_basis="All 3-hour UTC targets in each requested year, solar elevation at each nominal target",
                   thresholds_frozen_before_weather_read=True, selected_stations=int(len(selected)),
                   downloaded_station_years=sum(item["status"] in {"ok", "no_routine_target_records"} for item in ledger),
                   failed_station_years=sum("failed" in item["status"] or item["status"] == "not_found" for item in ledger),
                   routine_target_rows=int(len(observations)), emitted_rows=int(len(emitted)),
                   requested_output_slots=int(len(requested_slots)) if requested_slots is not None else None,
                   labelled_rows=int(observations.y.notna().sum()), positive_rows=int((observations.y == 1).sum()),
                   negative_rows=int((observations.y == 0).sum()), unknown_rows=int(observations.y.isna().sum()),
                   regions=region_inventory,
                   original_pilot_regions_with_both_classes=[r["region"] for r in region_inventory if r["role"] == "pilot" and r["positive_rows"] > 0 and r["negative_rows"] > 0],
                   extension_regions_with_both_classes=[r["region"] for r in region_inventory if r["role"] == "calibration_extension" and r["positive_rows"] > 0 and r["negative_rows"] > 0],
                   files=["observations.csv", "coverage.csv", "candidate_stations.csv", "selected_stations.csv", "download_ledger.csv", "label_reason_counts.csv", "plan.json"],
                   source_history=history_provenance)
    _write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    if len(selected) and not summary["downloaded_station_years"]:
        raise RuntimeError("No station-year CSV could be audited; see download_ledger.csv")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--years", nargs="+", type=int, default=[1995, 2015])
    parser.add_argument("--out", required=True)
    parser.add_argument("--regions", default=str(DEFAULT_REGIONS))
    parser.add_argument("--max-stations-per-region", type=int, default=3)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--cache", help="Raw NOAA CSV cache with source URL and SHA256 sidecars")
    parser.add_argument("--history-csv", help="Explicit local metadata snapshot instead of downloading the NOAA history")
    parser.add_argument("--frozen-plan", help="Reuse a prior plan.json's selected station identities, including unavailable stations")
    parser.add_argument("--timestamps", help="Optional CSV with exact three-hour UTC targets in slot or time column")
    parser.add_argument("--strict-qc", action="store_true", help="Use only QC 1/5 instead of default gross/full checks 0/1/4/5")
    parser.add_argument("--max-offset-minutes", type=float, default=30)
    args = parser.parse_args()
    if args.max_stations_per_region < 1:
        parser.error("max-stations-per-region must be positive")
    if not 0 <= args.max_offset_minutes < 90:
        parser.error("max-offset-minutes must be >=0 and <90 for the 3-hour grid")
    run(args)


if __name__ == "__main__":
    main()
