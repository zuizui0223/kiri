#!/usr/bin/env python3
"""Replay a metadata-fixed DWD Brocken source audit on complete UTC calendars.

Raw visibility, current-weather support and instrument-height provenance are
separate. Low visibility is not automatically fog. Missing hours/values and
unverified observer heights never become negative observations or ground-level
instrument heights. No ERA5, model fitting, prediction or evaluation is run.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import requests


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs/mci_dwd_visibility"
PROTOCOL_SHA256 = "f5ce58fa5ee1f0f7cea2dcdc9606004087977a45549f2206835d46188582ad86"
SOURCE_MANIFEST_SHA256 = "ef3c0e376a6bac74c380cb700bc6167cb638ee974ff6a357c26a625ef0242465"
ADDENDUM_SHA256 = "239c063c48fd4dd556f6a16a876739d7d1a990fd6c8266475da38af3610882c9"
UTC = timezone.utc
PRODUCT_PARAMETERS = {"visibility": "V_VV", "weather_phenomena": "WW", "cloud_type": "V_N"}
LABEL_COLUMNS = ("y_low_visibility_qn10", "y_confirmed_fog_qn10",
                 "y_low_visibility_qn3", "y_confirmed_fog_qn3")


class PublicNoAuth(requests.auth.AuthBase):
    def __call__(self, request):
        request.headers.pop("Authorization", None)
        return request


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def load_frozen():
    checks = [("protocol.json", PROTOCOL_SHA256), ("source_manifest.json", SOURCE_MANIFEST_SHA256),
              ("qn3_diagnostic_addendum.json", ADDENDUM_SHA256)]
    for name, expected in checks:
        if sha_file(DOCS / name) != expected:
            raise ValueError(f"Frozen DWD source specification changed: {name}")
    protocol = json.loads((DOCS / "protocol.json").read_text())
    for name, field in (("station_metadata.json", "metadata_file_sha256"),
                        ("weather_codebook.json", "codebook_sha256")):
        if sha_file(DOCS / name) != protocol[field]:
            raise ValueError("Frozen DWD metadata/codebook hash changed")
    manifest = json.loads((DOCS / "source_manifest.json").read_text())
    if manifest["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("Source manifest belongs to another protocol")
    return (protocol, manifest, json.loads((DOCS / "station_metadata.json").read_text()),
            json.loads((DOCS / "weather_codebook.json").read_text()))


def acquire(manifest, source_dir, download=False, get=requests.get):
    """Use only pinned public archives; changing bytes never trigger substitution."""
    source_dir = Path(source_dir)
    source_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for kind, spec in manifest["archives"].items():
        path = source_dir / spec["local_filename"]
        rec = dict(product=kind, url=spec["url"], path=str(path), from_cache=path.exists())
        if not path.exists():
            if not download:
                raise FileNotFoundError(f"Missing pinned archive: {path}; use --download")
            if not spec["url"].startswith("https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/"):
                raise ValueError("Source is outside the fixed public DWD collection")
            response = get(spec["url"], stream=True, timeout=(15, 60), auth=PublicNoAuth())
            temporary = path.with_suffix(".partial")
            try:
                if response.status_code != 200:
                    raise ValueError(f"DWD archive HTTP {response.status_code}; no alternative source")
                received = 0
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1048576):
                        received += len(block)
                        if received > spec["bytes"]:
                            raise ValueError("Downloaded archive exceeds its fixed byte count")
                        handle.write(block)
                if received != spec["bytes"] or sha_file(temporary) != spec["sha256"]:
                    raise ValueError("Downloaded DWD archive differs from the fixed SHA256/size")
                temporary.replace(path)
                rec["http_status"] = 200
            finally:
                response.close()
                if temporary.exists():
                    temporary.unlink()
        if path.stat().st_size != spec["bytes"] or sha_file(path) != spec["sha256"]:
            raise ValueError("Cached DWD archive differs from the fixed SHA256/size")
        rec.update(sha256=spec["sha256"], bytes=spec["bytes"],
                   verified_at_utc=datetime.now(UTC).isoformat())
        records.append(rec)
    return records


def numeric(token):
    """Only a literal missing token is missing; invalid values remain invalid."""
    if token is None or str(token).strip() == "":
        return None, "missing"
    try:
        value = float(str(token).strip())
    except ValueError:
        return None, "invalid_numeric"
    if value == -999:
        return None, "missing"
    if not math.isfinite(value):
        return None, "invalid_numeric"
    return value, "numeric"


def code_value(token):
    value, status = numeric(token)
    if value is None or value != int(value):
        return None
    return int(value)


def source_time(token):
    token = str(token).strip()
    if len(token) != 10 or not token.isdigit():
        raise ValueError("DWD reference time must use YYYYMMDDHH")
    return datetime.strptime(token, "%Y%m%d%H").replace(tzinfo=UTC)


def date_in_epoch(stamp, start, end):
    day = stamp.strftime("%Y%m%d")
    return (not start or start <= day) and (not end or day <= end)


def position_and_height(stamp, method, metadata):
    geography = [r for r in metadata["published_geographic_epochs"]
                 if date_in_epoch(stamp, r["von_datum"], r["bis_datum"])]
    if len(geography) != 1:
        raise ValueError("Missing or overlapping geographic metadata epoch")
    geo = geography[0]
    epochs = [r for r in metadata["published_visibility_device_epochs"]
              if date_in_epoch(stamp, r["Von_Datum"], r["Bis_Datum"])]
    out = dict(latitude=float(geo["Geogr.Breite"]), longitude=float(geo["Geogr.Laenge"]),
               station_elevation_m=float(geo["Stationshoehe"]),
               geographic_epoch_start=geo["von_datum"], geographic_epoch_end=geo["bis_datum"],
               measurement_elevation_m=None, elevation_m=None, sensor_height_agl_m=None,
               height_query_supported=False, dated_device_epoch_count=len(epochs),
               instrument_type=None, instrument_epoch_start=None, instrument_epoch_end=None,
               instrument_metadata_latitude=None, instrument_metadata_longitude=None,
               height_metadata_reason="visibility_method_unknown",
               horizontal_position_scope="dated_station_coordinate_proxy_for_rounded_sensor_coordinate")
    if method == "P":
        out["height_metadata_reason"] = "human_observer_height_unverified"
    elif method == "I":
        if len(epochs) != 1:
            out["height_metadata_reason"] = "instrument_epoch_missing_or_ambiguous"
        elif "FS11" not in epochs[0]["Geraetetyp Name"]:
            out["height_metadata_reason"] = "unreviewed_instrument_type"
        else:
            dev = epochs[0]
            base = float(dev["Stationshoehe [m]"])
            agl = float(dev["Geberhoehe ueber Grund [m]"])
            if not math.isfinite(base + agl) or agl < 0:
                raise ValueError("Invalid published instrument height")
            if not math.isclose(base, out["station_elevation_m"], abs_tol=0.01, rel_tol=0):
                raise ValueError("Instrument and geographic station-height references disagree")
            out.update(measurement_elevation_m=base + agl, elevation_m=base + agl,
                       sensor_height_agl_m=agl, height_query_supported=True,
                       instrument_type=dev["Geraetetyp Name"], instrument_epoch_start=dev["Von_Datum"],
                       instrument_epoch_end=dev["Bis_Datum"],
                       instrument_metadata_latitude=float(dev["Geo. Breite [Grad]"]),
                       instrument_metadata_longitude=float(dev["Geo. Laenge [Grad]"]),
                       height_metadata_reason="dated_FS11_instrument_height")
    return out


def endpoint_labels(visibility_m, qn_visibility, weather_code, qn_weather,
                    codebook, *, accepted_qn):
    """Native DWD code meanings, with an explicit QC policy and nullable targets."""
    if visibility_m is None or not math.isfinite(visibility_m) or visibility_m < 0:
        return None, "missing_or_invalid_visibility", None, "missing_or_invalid_visibility"
    if qn_visibility not in set(accepted_qn):
        return None, "visibility_quality_not_accepted", None, "visibility_quality_not_accepted"
    low = int(visibility_m < 1000)
    if qn_weather not in set(accepted_qn):
        return low, "accepted_visibility", None, "weather_quality_not_accepted_or_missing"
    entry = codebook["native_codes"].get(str(weather_code), {})
    if not entry.get("assigned", False):
        return low, "accepted_visibility", None, "weather_unreported_missing_reserved_or_invalid"
    if weather_code in codebook["current_local_fog_codes"]:
        return (low, "accepted_visibility", 1 if low else None,
                "current_local_fog_and_low_visibility" if low else "fog_code_visibility_conflict")
    if weather_code in codebook["ambiguous_fog_codes"]:
        return low, "accepted_visibility", None, "recent_distant_shallow_or_patchy_fog"
    if not low:
        return low, "accepted_visibility", 0, "explicit_nonfog_weather_and_visibility_ge_1000m"
    return low, "accepted_visibility", None, "low_visibility_without_current_local_fog_code"


def read_product(path, spec, kind, years, station_id="00722"):
    """Read only the two registered years into the normalized observation table."""
    records = {}
    input_rows = 0
    with zipfile.ZipFile(path) as source:
        if len(source.namelist()) != len(set(source.namelist())):
            raise ValueError("Duplicate ZIP member name")
        for name, expected in spec["members"].items():
            digest = hashlib.sha256()
            with source.open(name) as member:
                for block in iter(lambda: member.read(1048576), b""):
                    digest.update(block)
            if digest.hexdigest() != expected["sha256"]:
                raise ValueError("DWD archive member hash changed")
        # Time zone is explicit in the parameter metadata, not inferred from host settings.
        parameter_names = [name for name in spec["members"] if name.startswith("Metadaten_Parameter_")]
        if len(parameter_names) != 1:
            raise ValueError("Ambiguous parameter metadata")
        parameter_rows = csv.DictReader(io.StringIO(source.read(parameter_names[0]).decode("cp1252")), delimiter=";")
        parameter_rows.fieldnames = [x.strip() for x in parameter_rows.fieldnames]
        metadata_rows = [r for r in parameter_rows if str(r.get("Stations_ID", "")).strip().isdigit()]
        for year in years:
            active = [r for r in metadata_rows if r.get("Parameter", "").strip() == PRODUCT_PARAMETERS[kind]
                      and date_in_epoch(datetime(year, 1, 1, tzinfo=UTC), r["Von_Datum"].strip(), r["Bis_Datum"].strip())
                      and date_in_epoch(datetime(year, 12, 31, tzinfo=UTC), r["Von_Datum"].strip(), r["Bis_Datum"].strip())]
            if len(active) != 1 or active[0]["Zusatz-Info"].strip() != "in UTC":
                raise ValueError("Selected year lacks explicit UTC parameter metadata")
        with io.TextIOWrapper(source.open(spec["product_member"]), encoding="cp1252", newline="") as handle:
            reader = csv.DictReader(handle, delimiter=";")
            original_header = reader.fieldnames
            reader.fieldnames = [x.strip().upper() for x in original_header]
            needed = {"STATIONS_ID", "MESS_DATUM", "QN_8", PRODUCT_PARAMETERS[kind]}
            if not needed <= set(reader.fieldnames):
                raise ValueError("Unexpected DWD product schema")
            for row in reader:
                input_rows += 1
                stamp = row["MESS_DATUM"].strip()
                if len(stamp) != 10 or not stamp.isdigit():
                    raise ValueError("Invalid reference timestamp")
                if int(stamp[:4]) not in years:
                    continue
                stamp = source_time(stamp)
                if int(row["STATIONS_ID"].strip()) != int(station_id):
                    raise ValueError("Unexpected station in a fixed single-station product")
                if stamp in records:
                    raise ValueError("Duplicate station/reference-hour key")
                records[stamp] = {k: v.strip() if isinstance(v, str) else v for k, v in row.items() if k}
    return records, dict(product=kind, input_rows=input_rows, selected_rows=len(records),
                         source_product_member=spec["product_member"], original_header=original_header,
                         selected_years=list(years), duplicate_keys=0, time_zone="UTC")


def build_hourly(products, protocol, metadata, codebook):
    rows = []
    for year in protocol["normalized_years"]:
        stamp = datetime(year, 1, 1, tzinfo=UTC)
        end = datetime(year + 1, 1, 1, tzinfo=UTC)
        while stamp < end:
            vv = products["visibility"].get(stamp)
            ww = products["weather_phenomena"].get(stamp)
            cs = products["cloud_type"].get(stamp)
            vis, vis_status = numeric(vv.get("V_VV") if vv else None)
            if vis is not None and vis < 0:
                vis, vis_status = None, "invalid_negative_visibility"
            method = vv.get("V_VV_I", "") if vv else ""
            qv = code_value(vv.get("QN_8")) if vv else None
            qw = code_value(ww.get("QN_8")) if ww else None
            weather = code_value(ww.get("WW")) if ww else None
            entry = codebook["native_codes"].get(str(weather), {})
            record = dict(station_id="DWD_00722", source_station_id="00722", station_name="Brocken",
                region="Harz", time=stamp.isoformat(), year=year, month=stamp.month, hour_utc=stamp.hour,
                source_time_scope="DWD_reference_hour_UTC_not_a_reconstructed_subhour_measurement_window",
                visibility_source_present=vv is not None, visibility_raw=vv.get("V_VV") if vv else None,
                visibility_m=vis, visibility_value_status=vis_status, qn_visibility=qv,
                visibility_method=method or None, **position_and_height(stamp, method, metadata),
                weather_source_present=ww is not None, qn_weather=qw,
                weather_code_raw=ww.get("WW") if ww else None, weather_code=weather,
                weather_text_raw=ww.get("WW_TEXT") if ww else None,
                weather_assigned_code=bool(entry.get("assigned", False)),
                weather_codebook_description=entry.get("description_de"),
                weather_native_code_block=entry.get("native_code_block"),
                cloud_source_present=cs is not None, qn_cloud=code_value(cs.get("QN_8")) if cs else None,
                cloud_cover_raw=cs.get("V_N") if cs else None,
                cloud_measurement_method=cs.get("V_N_I") if cs else None)
            for layer in range(1, 5):
                # Retain native meanings. Missing layer/base data do not imply clear sky.
                for source_key, name in (("CS", "type_code_raw"), ("CSA", "type_abbreviation_raw"),
                                         ("HHS", "lower_boundary_m_raw"), ("NS", "cover_raw")):
                    record[f"cloud_layer_{layer}_{name}"] = cs.get(f"V_S{layer}_{source_key}") if cs else None
            for qn in (10, 3):
                low, low_reason, fog, fog_reason = endpoint_labels(vis, qv, weather, qw, codebook, accepted_qn=[qn])
                record[f"y_low_visibility_qn{qn}"] = low
                record[f"low_visibility_qn{qn}_reason"] = low_reason
                record[f"y_confirmed_fog_qn{qn}"] = fog
                record[f"confirmed_fog_qn{qn}_reason"] = fog_reason
            rows.append(record)
            stamp += timedelta(hours=1)
    return rows


def coverage(rows, group_fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in group_fields)].append(row)
    results = []
    for key, group in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        count = lambda predicate: sum(bool(predicate(r)) for r in group)
        rec = dict(zip(group_fields, key))
        rec.update(calendar_hours=len(group), visibility_source_hours=count(lambda r: r["visibility_source_present"]),
            visibility_valid_hours=count(lambda r: r["visibility_m"] is not None),
            visibility_absent_hours=count(lambda r: not r["visibility_source_present"]),
            visibility_present_but_missing_or_invalid_hours=count(lambda r: r["visibility_source_present"] and r["visibility_m"] is None),
            weather_source_hours=count(lambda r: r["weather_source_present"]),
            weather_assigned_code_hours=count(lambda r: r["weather_assigned_code"]),
            weather_explicit_not_reported_hours=count(lambda r: r["weather_code"] == -1),
            cloud_source_hours=count(lambda r: r["cloud_source_present"]),
            height_query_supported_hours=count(lambda r: r["height_query_supported"]),
            visibility_instrument_hours=count(lambda r: r["visibility_method"] == "I"),
            visibility_person_hours=count(lambda r: r["visibility_method"] == "P"),
            qn_visibility_counts=json.dumps(dict(sorted(Counter(str(r["qn_visibility"]) for r in group if r["visibility_source_present"]).items()))),
            qn_weather_counts=json.dumps(dict(sorted(Counter(str(r["qn_weather"]) for r in group if r["weather_source_present"]).items()))))
        for label in LABEL_COLUMNS:
            rec[label + "_known"] = count(lambda r: r[label] is not None)
            rec[label + "_positive"] = count(lambda r: r[label] == 1)
            rec[label + "_negative"] = count(lambda r: r[label] == 0)
            rec[label + "_unknown"] = count(lambda r: r[label] is None)
            rec[label + "_known_with_height"] = count(lambda r: r[label] is not None and r["height_query_supported"])
            rec[label + "_positive_with_height"] = count(lambda r: r[label] == 1 and r["height_query_supported"])
            rec[label + "_negative_with_height"] = count(lambda r: r[label] == 0 and r["height_query_supported"])
        results.append(rec)
    return results


def write_csv(path, rows, compressed=False):
    """Explicit first-row schema is identical for every row; no JSON-cache reload."""
    path = Path(path)
    if not rows:
        raise ValueError("No normalized source rows")
    def emit(handle):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if compressed:
        with path.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as compressed_handle:
                with io.TextIOWrapper(compressed_handle, encoding="utf-8", newline="") as text_handle:
                    emit(text_handle)
    else:
        with path.open("w", encoding="utf-8", newline="") as handle:
            emit(handle)


def run(source_dir, out, download=False):
    protocol, manifest, metadata, codebook = load_frozen()
    retrievals = acquire(manifest, source_dir, download=download)
    products, source_audits = {}, []
    for kind, spec in manifest["archives"].items():
        products[kind], audit = read_product(Path(source_dir) / spec["local_filename"], spec, kind,
                                             protocol["normalized_years"])
        source_audits.append(audit)
    rows = build_hourly(products, protocol, metadata, codebook)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"hourly_observations.csv.gz": rows,
              "coverage_by_year.csv": coverage(rows, ["year"]),
              "coverage_by_month.csv": coverage(rows, ["year", "month"]),
              "coverage_by_utc_hour.csv": coverage(rows, ["year", "hour_utc"]),
              "coverage_by_height_reason.csv": coverage(rows, ["year", "height_metadata_reason"])}
    for name, records in tables.items():
        write_csv(out / name, records, compressed=name.endswith(".gz"))
    summary = dict(status="normalized_source_audit_completed", protocol_sha256=PROTOCOL_SHA256,
        source_manifest_sha256=SOURCE_MANIFEST_SHA256, qn3_addendum_sha256=ADDENDUM_SHA256,
        source_parser_sha256=sha_file(Path(__file__)), station_id="DWD_00722", primary_year=2020,
        secondary_source_year=2017, calendar_rows=len(rows), source_audits=source_audits,
        retrievals=retrievals, coverage_by_year=tables["coverage_by_year.csv"],
        strict_qn10_support=sum(r["y_low_visibility_qn10"] is not None for r in rows),
        qn3_registration="Explicit after-source-inspection diagnostic; original QN10 endpoints remain unchanged.",
        measurement_height="Only dated FS11 instrumental I observations receive finite measurement elevation. Person observations and device gaps remain unknown; station altitude is retained separately.",
        coordinate_precision="Dated station coordinates are a proxy for the optical sensor; device coordinates are rounded to two decimals. Not a surveyed 90m optical volume.",
        temporal_support="Complete reference-hour UTC calendar. Hourly values do not measure every second or reconstruct duration between observations.",
        visibility_endpoint="Visibility<1000m; not automatically cloud/fog and not canopy truth.",
        fog_endpoint="Source-code-confirmed current local fog/ice-fog plus visibility<1000m; still a source-defined proxy.",
        noaa_independence="DWD is a separate distribution/processing source, with SYNOP origin documented in its metadata; this is not an assertion of independent meteorological measurement from all NOAA archives.",
        outcomes_used_for_site_selection=False, model_scores_computed=False, era5_extracted=False,
        model_training_executed=False, external_model_evaluation_executed=False, release_ready=False,
        output_sha256={name: sha_file(out / name) for name in tables},
        outputs={name: dict(rows=len(data), sha256=sha_file(out / name), bytes=(out / name).stat().st_size)
                 for name, data in tables.items()})
    write_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="results/mci_dwd_visibility/source")
    parser.add_argument("--out", default="results/mci_dwd_visibility/normalized")
    parser.add_argument("--download", action="store_true", help="Download absent archives from their exact pinned public URLs")
    args = parser.parse_args()
    result = run(args.source_dir, args.out, args.download)
    print(json.dumps({key: result[key] for key in ("status", "calendar_rows", "strict_qn10_support", "release_ready")}))


if __name__ == "__main__":
    main()
