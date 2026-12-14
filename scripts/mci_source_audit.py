#!/usr/bin/env python3
"""Audit Swiss daily fog occurrence against sampled NOAA source support.

This is a source audit, not hourly validation. A daily official fog occurrence
is never expanded into hourly labels. Even eight negative NOAA routine reports
do not establish that no fog occurred between those observations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path


YEARS = (1995, 2005, 2015, 2018)
SITES = {
    "JUN": {"noaa_station_id": "06730099999", "wigos_id": "0-20000-0-06730"},
    "SAE": {"noaa_station_id": "06680099999", "wigos_id": "0-20000-0-06680"},
}
NOAA_TO_ABBR = {v["noaa_station_id"]: k for k, v in SITES.items()}
UTC = timezone.utc
OFFICIAL_DEFAULT = "results/mci_station_history_next/official_daily/daily_fog.csv"
NOAA_DEFAULT = "results/mci_transfer_ci/mci-transfer-corrected-results/observations/observations.csv"
LEDGER_DEFAULT = "results/mci_transfer_ci/mci-transfer-corrected-results/observations/download_ledger.csv"
METADATA_DEFAULT = "docs/mci_station_history_next/station_metadata.json"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_time(token):
    value = datetime.fromisoformat(str(token).replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("An explicit timezone is required; local time is not inferred")
    return value.astimezone(UTC)


def label_value(token):
    if token is None or str(token).strip() == "":
        return None
    value = float(token)
    if not math.isfinite(value) or value not in (0, 1):
        raise ValueError(f"Invalid binary label token: {token!r}")
    return int(value)


def bool_value(token):
    if token in (True, "True", "true", "1"):
        return True
    if token in (False, "False", "false", "0"):
        return False
    raise ValueError(f"Invalid boolean token: {token!r}")


def read_official(path, years=YEARS):
    records = {}
    counts = Counter()
    hashes = defaultdict(set)
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            counts["input_rows"] += 1
            abbr = row["station_abbr"]
            if abbr not in SITES:
                counts["excluded_other_station_rows"] += 1
                continue
            if row["noaa_station_id"] != SITES[abbr]["noaa_station_id"]:
                raise ValueError("Official station/NOAA mapping differs from fixed WIGOS mapping")
            day = utc_time(row["day_start_utc"])
            if day.hour or day.minute or day.second or day.microsecond:
                raise ValueError("Official source calendar key must be midnight UTC")
            if day.year not in years:
                counts["excluded_other_year_rows"] += 1
                continue
            key = abbr, day.date()
            if key in records:
                raise ValueError(f"Duplicate official station/day key: {key}")
            present = bool_value(row["source_daily_row_present"])
            within_inventory = bool_value(row["within_fog_inventory_period"])
            value = label_value(row["fog_day"])
            if value is not None and (not present or not within_inventory):
                raise ValueError("Known official label without an available source/inventory period")
            status = row["fog_status"]
            if value == 1 and status != "observed_fog_day":
                raise ValueError("Official positive flag/status disagreement")
            if value == 0 and status != "observed_nonfog_day":
                raise ValueError("Official negative flag/status disagreement")
            if value is None and status in {"observed_fog_day", "observed_nonfog_day"}:
                raise ValueError("Official missing flag/status disagreement")
            records[key] = dict(value=value, source_row_present=present, within_inventory=within_inventory,
                                status=status, source_sha256=row["source_sha256"])
            hashes[abbr].add(row["source_sha256"])
            counts["selected_rows"] += 1
    return records, dict(counts), {k: sorted(v) for k, v in hashes.items()}


def read_noaa(path, years=YEARS):
    """Group actual UTC report days; reject ambiguous cross-day slot assignment."""
    days = defaultdict(list)
    counts = Counter()
    reasons = Counter()
    used_slots, used_times = set(), set()
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            counts["input_rows"] += 1
            station = row["station_id"]
            if station not in NOAA_TO_ABBR:
                counts["excluded_other_station_rows"] += 1
                continue
            actual = utc_time(row["time"])
            slot = utc_time(row["slot"])
            if actual.year not in years:
                counts["excluded_other_year_rows"] += 1
                continue
            if actual.date() != slot.date():
                raise ValueError("Actual UTC source day differs from slot day; separate calendar accounting is required")
            if slot.hour % 3 or slot.minute or slot.second or slot.microsecond:
                raise ValueError("NOAA assigned slot is outside the eight daily 3-hour routine slots")
            if abs((actual - slot).total_seconds()) > 1800:
                raise ValueError("NOAA report is more than 30 minutes from its assigned routine slot")
            if row["source_key"] != f"{actual.year}/{station}.csv":
                raise ValueError("NOAA source key does not match the fixed station and UTC year")
            slot_key, time_key = (station, slot), (station, actual)
            if slot_key in used_slots or time_key in used_times:
                raise ValueError("Duplicate NOAA station/time or station/slot key")
            used_slots.add(slot_key)
            used_times.add(time_key)
            abbr = NOAA_TO_ABBR[station]
            value = label_value(row["y"])
            item = dict(value=value, time=actual, slot=slot, source_key=row["source_key"],
                        label_reason=row["label_reason"], label_scope=row.get("label_scope", ""))
            days[(abbr, actual.date())].append(item)
            reasons[(abbr, station, actual.year, row["label_reason"], "unknown" if value is None else str(value))] += 1
            counts["selected_rows"] += 1
            counts["nonzero_time_slot_offset_rows"] += int(actual != slot)
    return dict(days), dict(counts), reasons


def calendar_days(year):
    day = datetime(year, 1, 1, tzinfo=UTC).date()
    stop = datetime(year + 1, 1, 1, tzinfo=UTC).date()
    while day < stop:
        yield day
        day += timedelta(days=1)


def build_daily(official, noaa, years=YEARS):
    """Emit one row per station/day. There is deliberately no hourly output."""
    rows = []
    for abbr, site in SITES.items():
        for year in years:
            for day in calendar_days(year):
                source = official.get((abbr, day))
                records = noaa.get((abbr, day), [])
                count = len(records)
                if count > 8 or len({r["slot"] for r in records}) != count:
                    raise ValueError("More than one report per expected daily slot")
                positive = sum(r["value"] == 1 for r in records)
                negative = sum(r["value"] == 0 for r in records)
                unknown = sum(r["value"] is None for r in records)
                absent = 8 - count
                if positive + negative + unknown + absent != 8:
                    raise ValueError("NOAA sampled-support counts do not partition eight slots")
                if positive:
                    noaa_state = "at_least_one_positive_record"
                elif count == 0:
                    noaa_state = "no_reports"
                elif negative == 0:
                    noaa_state = "reports_present_labels_unknown"
                elif negative == 8:
                    noaa_state = "eight_sampled_records_negative"
                else:
                    noaa_state = "some_sampled_negatives_with_unknown_or_absent"
                value = source["value"] if source else None
                official_state = ("fog_reported_in_daily_summary" if value == 1 else
                                  "no_fog_reported_in_daily_summary" if value == 0 else
                                  "fog_field_unknown" if source and source["source_row_present"] else
                                  "source_daily_row_absent")
                rows.append(dict(
                    station_abbr=abbr, noaa_station_id=site["noaa_station_id"],
                    day_start_utc=f"{day.isoformat()}T00:00:00Z", year=year, month=day.month,
                    official_calendar_row_present=source is not None,
                    official_source_row_present=bool(source and source["source_row_present"]),
                    official_within_fog_inventory=bool(source and source["within_inventory"]),
                    official_fog_day=value, official_known=value is not None,
                    official_status=official_state,
                    noaa_expected_slots=8, noaa_records=count, noaa_positive_records=positive,
                    noaa_negative_records=negative, noaa_unknown_records=unknown, noaa_absent_slots=absent,
                    noaa_any_positive_record=positive > 0, noaa_any_known_record=positive + negative > 0,
                    noaa_all_8_slots_known=positive + negative == 8,
                    noaa_all_8_sampled_records_negative=negative == 8,
                    noaa_sampled_support_status=noaa_state,
                    common_official_known_and_noaa_any_known_record=value is not None and positive + negative > 0,
                    common_official_known_and_noaa_all_8_slots_known=value is not None and positive + negative == 8,
                    official_fog_day_without_noaa_positive_record=value == 1 and positive == 0,
                    official_source_sha256=source["source_sha256"] if source else "",
                    noaa_source_keys="|".join(sorted({r["source_key"] for r in records})),
                ))
    return rows


def summarize(daily):
    grouped = defaultdict(list)
    for row in daily:
        grouped[(row["station_abbr"], row["noaa_station_id"], row["year"])].append(row)
    result = []
    for (abbr, station, year), rows in sorted(grouped.items()):
        count = lambda predicate: sum(bool(predicate(r)) for r in rows)
        out = dict(station_abbr=abbr, noaa_station_id=station, year=year, calendar_days=len(rows),
                   official_calendar_rows=count(lambda r: r["official_calendar_row_present"]),
                   official_source_available_days=count(lambda r: r["official_source_row_present"]),
                   official_known_fog_flag_days=count(lambda r: r["official_known"]),
                   official_fog_days=count(lambda r: r["official_fog_day"] == 1),
                   official_recorded_nonfog_days=count(lambda r: r["official_fog_day"] == 0),
                   official_unknown_fog_flag_days=count(lambda r: not r["official_known"]),
                   official_source_absent_days=count(lambda r: not r["official_source_row_present"]),
                   noaa_expected_slots=sum(r["noaa_expected_slots"] for r in rows),
                   noaa_observed_records=sum(r["noaa_records"] for r in rows),
                   noaa_positive_records=sum(r["noaa_positive_records"] for r in rows),
                   noaa_negative_records=sum(r["noaa_negative_records"] for r in rows),
                   noaa_unknown_records=sum(r["noaa_unknown_records"] for r in rows),
                   noaa_absent_slots=sum(r["noaa_absent_slots"] for r in rows),
                   noaa_days_with_any_report=count(lambda r: r["noaa_records"] > 0),
                   noaa_days_without_reports=count(lambda r: r["noaa_records"] == 0),
                   noaa_days_with_any_known_record=count(lambda r: r["noaa_any_known_record"]),
                   noaa_days_with_any_positive_record=count(lambda r: r["noaa_any_positive_record"]),
                   noaa_days_with_unknown_record=count(lambda r: r["noaa_unknown_records"] > 0),
                   noaa_days_with_absent_slot=count(lambda r: r["noaa_absent_slots"] > 0),
                   noaa_days_with_all_8_reports=count(lambda r: r["noaa_records"] == 8),
                   noaa_days_with_all_8_slots_known=count(lambda r: r["noaa_all_8_slots_known"]),
                   noaa_days_with_all_8_sampled_records_negative=count(lambda r: r["noaa_all_8_sampled_records_negative"]),
                   common_official_known_and_noaa_any_report_days=count(lambda r: r["official_known"] and r["noaa_records"] > 0),
                   common_official_known_and_noaa_any_known_record_days=count(lambda r: r["common_official_known_and_noaa_any_known_record"]),
                   common_official_known_and_noaa_all_8_slots_known_days=count(lambda r: r["common_official_known_and_noaa_all_8_slots_known"]),
                   common_days_with_positive_in_both_summaries=count(lambda r: r["official_fog_day"] == 1 and r["noaa_any_positive_record"]),
                   official_fog_days_without_noaa_positive_record=count(lambda r: r["official_fog_day_without_noaa_positive_record"]),
                   official_fog_days_without_noaa_reports=count(lambda r: r["official_fog_day"] == 1 and r["noaa_records"] == 0),
                   official_fog_days_with_noaa_reports_but_all_labels_unknown=count(lambda r: r["official_fog_day"] == 1 and r["noaa_sampled_support_status"] == "reports_present_labels_unknown"),
                   official_fog_days_with_noaa_some_negatives_and_unknown_or_absent=count(lambda r: r["official_fog_day"] == 1 and r["noaa_sampled_support_status"] == "some_sampled_negatives_with_unknown_or_absent"),
                   official_fog_days_with_all_8_sampled_noaa_records_negative=count(lambda r: r["official_fog_day"] == 1 and r["noaa_all_8_sampled_records_negative"]),
                   official_nonfog_summary_days_with_noaa_positive_record=count(lambda r: r["official_fog_day"] == 0 and r["noaa_any_positive_record"]),
                   official_unknown_days_with_noaa_positive_record=count(lambda r: not r["official_known"] and r["noaa_any_positive_record"]),
                   official_fog_days_with_noaa_unknown_record=count(lambda r: r["official_fog_day"] == 1 and r["noaa_unknown_records"] > 0),
                   official_fog_days_with_noaa_absent_slot=count(lambda r: r["official_fog_day"] == 1 and r["noaa_absent_slots"] > 0),
                   source_regime_concern_official_fog_but_no_noaa_positive=(count(lambda r: r["official_fog_day"] == 1) > 0 and count(lambda r: r["noaa_any_positive_record"]) == 0))
        result.append(out)
    return result


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty audit table")
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_metadata(path, official_hashes):
    items = json.loads(Path(path).read_text())
    index = {i["station_abbr"]: i for i in items}
    if len(index) != len(items):
        raise ValueError("Duplicate official station metadata keys")
    evidence = []
    for abbr, site in SITES.items():
        item = index[abbr]
        if item["noaa_station_id"] != site["noaa_station_id"] or item["current_metadata"]["station_wigos_id"] != site["wigos_id"]:
            raise ValueError("Official WIGOS metadata does not support the fixed station mapping")
        if official_hashes.get(abbr) != [item["source_sha256"]]:
            raise ValueError("Official daily source hashes differ from the acquisition metadata")
        evidence.append(dict(station_abbr=abbr, **site, official_source_url=item["advertised_asset_url"],
                             official_source_sha256=item["source_sha256"],
                             historical_coordinate_epoch_verified=False))
    return evidence


def read_noaa_source_ledger(path, summaries):
    selected = {(r["noaa_station_id"], r["year"]): r for r in summaries}
    found = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["station_id"], int(row["year"])
            if key not in selected:
                continue
            if key in found:
                raise ValueError("Duplicate NOAA source ledger station/year")
            expected = selected[key]
            if row["status"] != "ok":
                raise ValueError("NOAA source ledger does not indicate an acquired source")
            for ledger_key, summary_key in (("routine_target_rows", "noaa_observed_records"),
                                            ("positive_rows", "noaa_positive_records"),
                                            ("negative_rows", "noaa_negative_records"),
                                            ("unknown_rows", "noaa_unknown_records")):
                if int(float(row[ledger_key])) != expected[summary_key]:
                    raise ValueError(f"NOAA ledger count mismatch: {key}, {ledger_key}")
            found[key] = {k: row[k] for k in ("station_id", "year", "source_key", "url", "sha256", "bytes", "retrieved_utc", "status")}
    if set(found) != set(selected):
        raise ValueError("Missing selected station/year in NOAA source ledger")
    return [found[k] for k in sorted(found)]


def run(official_path, noaa_path, ledger_path, metadata_path, out_dir):
    official, official_counts, official_hashes = read_official(official_path)
    noaa, noaa_counts, reasons = read_noaa(noaa_path)
    daily = build_daily(official, noaa)
    summary = summarize(daily)
    mapping = verify_metadata(metadata_path, official_hashes)
    raw_noaa = read_noaa_source_ledger(ledger_path, summary)
    matrix = Counter((r["station_abbr"], r["noaa_station_id"], r["year"], r["official_status"], r["noaa_sampled_support_status"]) for r in daily)
    matrix_rows = [dict(station_abbr=k[0], noaa_station_id=k[1], year=k[2], official_status=k[3], noaa_sampled_support_status=k[4], days=v) for k, v in sorted(matrix.items())]
    reason_rows = [dict(station_abbr=k[0], noaa_station_id=k[1], year=k[2], label_reason=k[3], label_state=k[4], records=v) for k, v in sorted(reasons.items())]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"daily_audit.csv": daily, "station_year_summary.csv": summary,
              "source_support_matrix.csv": matrix_rows, "noaa_label_reason_counts.csv": reason_rows}
    for name, rows in tables.items():
        write_csv(out / name, rows)
    manifest = {
        "audit_id": "mci-swiss-daily-source-audit-1", "created_at_utc": datetime.now(UTC).isoformat(),
        "purpose": "Same-station, same-year source-support audit; not hourly validation or a new independent holdout.",
        "years": list(YEARS), "excluded_future_years": [2019, 2020],
        "exclusion_reason": "No NOAA input for 2019/2020 in this corrected full-routine panel; absent records are not negative observations.",
        "calendar": "Complete UTC source-calendar days for both fixed stations in each selected year; 8 assigned NOAA routine slots/day.",
        "noaa_grouping": "Actual report timestamps converted to UTC before calendar-day grouping. Cross-day assignment to routine slots is rejected; selected actual data have zero time/slot offset.",
        "official_support": "Published binary fog occurrence at least once among visual observations on the source day; individual observation times and duration unavailable.",
        "noaa_support": "Existing corrected visibility/present-weather proxy labels at sampled routine times; unknown labels and absent slots remain separate.",
        "common_known_definition": "Official daily flag known AND at least one NOAA record that day has a known proxy label; not two equivalent known daily truth labels.",
        "interpretation_limits": [
            "A daily fog flag is not copied to hourly rows.",
            "Eight sampled negative reports do not exclude fog between reports.",
            "Different daily summaries are not, by themselves, contradictions or individual NOAA label errors.",
            "No false-positive/false-negative rate, hourly AUC, probability, or model score is computed.",
            "These are two distribution/aggregation sources from the same stations, not independent forest/canopy truth.",
        ],
        "inputs": {name: {"path": str(path), "sha256": file_sha256(path), "bytes": Path(path).stat().st_size}
                   for name, path in (("official_normalized_daily", official_path), ("corrected_noaa_routine", noaa_path), ("noaa_download_ledger", ledger_path), ("official_station_metadata", metadata_path))},
        "official_input_accounting": official_counts, "noaa_input_accounting": noaa_counts,
        "mapping_evidence": mapping, "inherited_noaa_raw_source_ledger": raw_noaa,
        "raw_noaa_hash_note": "Raw-file hashes and URLs are inherited from the corrected acquisition ledger; normalized input and ledger hashes are computed locally in this audit.",
        "daily_rows": len(daily), "station_year_rows": len(summary),
        "outputs": {name: {"rows": len(rows), "sha256": file_sha256(out / name)} for name, rows in tables.items()},
        "model_fitted": False, "model_evaluation_executed": False, "hourly_labels_added": 0,
        "training_inputs_modified": False, "existing_protocols_modified": False, "release_ready": False,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return manifest, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", default=OFFICIAL_DEFAULT)
    parser.add_argument("--noaa", default=NOAA_DEFAULT)
    parser.add_argument("--ledger", default=LEDGER_DEFAULT)
    parser.add_argument("--metadata", default=METADATA_DEFAULT)
    parser.add_argument("--out", default="results/mci_source_audit")
    args = parser.parse_args()
    manifest, _ = run(args.official, args.noaa, args.ledger, args.metadata, args.out)
    print(json.dumps({"daily_rows": manifest["daily_rows"], "station_year_rows": manifest["station_year_rows"],
                      "hourly_labels_added": 0, "model_evaluation_executed": False, "out": args.out}))


if __name__ == "__main__":
    main()
