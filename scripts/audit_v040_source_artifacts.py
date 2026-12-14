"""Replay the frozen V0.40 source artifacts and explain unknown nominal slots.

This CLI reads local archived responses only. It does not acquire observations,
retrieve weather, load model bundles, or fit/infer any model. The raw phase
verifies GitHub ZIP receipts, manifests, original bodies/headers/sidecars and
all 48 full-year decoded inventories, then reproduces the documented labels.
The reasons phase refines only the diagnostic description of already-unknown
slots. It never changes a fog label, a denominator, or an eligibility rule.

Run all phases into a fresh output directory, or use verify to check the saved
compact evidence without rereading or re-decoding the raw responses. ZIPs and
shard-local download_receipt.json files are part of the audit input contract;
the receipts must identify the locked run and commit below.
"""
import argparse
import csv
import gzip
import io
import json
import pathlib

import numpy as np
import pandas as pd
from scripts import physics_ml_high_source_reference as source
from scripts.physics_ml_ghcnh_migration_audit import TIME
from scripts.physics_ml_ghcnh_report_bridge import ROUTINE, EXPECTED_SOURCE, source_kind

COMMIT = "54f244ec2cdc9b4da846263fd192faae9ee9f90a"
RUN_ID = 49303581044


def endpoint_totals(d):
    answer = {}
    for prefix in ("sparse", "ref"):
        n, known, fog = (int(d[prefix + "_" + k].sum()) for k in ("n", "known", "fog"))
        answer[prefix] = dict(n=n, known=known, fog=fog,
            coverage=known / n if n else None, observed_rate=fog / known if known else None,
            positive_sites=int(d[prefix + "_fog"].gt(0).sum()),
            no_known_sites=int(d[prefix + "_known"].eq(0).sum()),
            known_zero_positive_sites=int((d[prefix + "_known"].gt(0) & d[prefix + "_fog"].eq(0)).sum()))
    return answer


def group_summary(d, key):
    answer = []
    for value, group in d.groupby(key, sort=True):
        answer.append(dict(group=str(value), **source.count_support(group),
            endpoints=endpoint_totals(group), coverage_classes=group.coverage_class.value_counts().to_dict()))
    return answer


def raw_audit(shards, plan, screen, output):
    root, out = pathlib.Path(shards), pathlib.Path(output)
    out.mkdir(parents=True, exist_ok=True)
    p, sites = source.read_plan(pathlib.Path(plan))
    lookup = sites.set_index("STATION", drop=False)
    frames, manifests, receipts, headers, month_rows = [], [], [], [], []
    qualities, tokens, reasons, replay_rows = [], [], [], []
    raw_bytes, raw_rows, annual_rows = 0, 0, 0
    for shard in range(4):
        folder = root / f"shard_{shard}"
        manifest = json.loads((folder / "input_manifest.json").read_text())
        receipt = json.loads((folder / "download_receipt.json").read_text())
        assert receipt["head_sha"] == COMMIT and receipt["run_id"] == RUN_ID
        assert source.file_sha256(root / (receipt["artifact_name"] + ".zip")) == receipt["zip_sha256"]
        source.validate_manifest(manifest, p, shard)
        source.validate_outputs(folder, manifest)
        assert manifest["code_sha256"] == source.file_sha256(source.__file__)
        d = source.reference_frame(folder / "reference_sites.csv.gz")
        source.validate_reference(d, source.selected_sites(p, shard))
        actual_summary = source.count_support(d)
        stored_summary = json.loads((folder / "summary.json").read_text())
        assert all(stored_summary[key] == value for key, value in actual_summary.items())
        receipts.append(receipt)
        manifests.append(dict(shard=shard, input_manifest_sha256=source.file_sha256(folder / "input_manifest.json"),
            reference_sha256=source.file_sha256(folder / "reference_sites.csv.gz"),
            provenance_sha256=source.file_sha256(folder / "provenance.json"), **actual_summary))
        old = d.set_index("STATION", drop=False)
        for pro in json.loads((folder / "provenance.json").read_text()):
            sid = pro["STATION"]
            station = lookup.loc[sid].to_dict()
            row = old.loc[sid]
            hourly = source.read_csv(folder / "decoded" / pro["decoded_archive"])
            annual_rows += len(hourly)
            h = pd.DatetimeIndex(hourly.slot)
            for prefix, scope in (("sparse", "sparse3h"), ("ref", "reference3h")):
                for month in range(1, 13):
                    mask = hourly[scope].to_numpy(bool) & (h.month == month)
                    values = hourly.fog.to_numpy(float)[mask]
                    n = int(mask.sum())
                    known = int(np.isfinite(values).sum())
                    fog = int(np.nansum(values))
                    month_rows.append(dict(STATION=sid, year=2019, scope=scope, month=month,
                        n=n, known=known, fog=fog, coverage=known / n if n else 0.,
                        month_at_half_known=bool(n and known / n >= .5)))
            if not pro["downloaded"]:
                replay_rows.append(dict(STATION=sid, downloaded=False, replay="failed_request_unknown_inventory"))
                continue
            raw = gzip.decompress((folder / "raw" / pro["archive"]).read_bytes())
            assert len(raw) == pro["bytes"] and source.digest(raw) == pro["sha256"]
            raw_bytes += len(raw)
            lines = csv.reader(io.StringIO(raw.decode("utf-8-sig")), delimiter="|")
            header = [field.strip() for field in next(lines)]
            widths = {}
            count = 0
            for fields in lines:
                if not fields:
                    continue
                count += 1
                widths[len(fields)] = widths.get(len(fields), 0) + 1
            assert set(widths) <= {len(header)}
            identity_header = ("Station_ID" in header or "STATION" in header)
            assert identity_header and all(field in header for field in ("Year", "Month", "Day", "Hour", "Minute", "visibility"))
            headers.append(dict(STATION=sid, GHCN_ID=station["GHCN_ID"], columns=len(header),
                unique_columns=len(set(header)), records=count, bytes=len(raw),
                header_sha256=source.digest(raw.splitlines(keepends=True)[0]),
                canonical_header_sha256=source.digest(json.dumps(header, separators=(",", ":")).encode()),
                raw_sha256=pro["sha256"], raw_archive_sha256=pro["raw_archive_sha256"],
                sidecar_sha256=pro["raw_sidecar_sha256"], decoded_sha256=pro["decoded_sha256"]))
            parsed = source.parse_successor(raw, sid, station["GHCN_ID"], 2019)
            assert len(parsed) == count
            raw_rows += count
            replay, replay_hourly, _, _, _ = source.station_reference(station, parsed)
            assert row["status"] == "ok"
            for prefix in ("sparse", "ref"):
                for field in source.ENDPOINT_FIELDS:
                    key = prefix + "_" + field
                    assert np.isclose(replay[key], row[key], rtol=0, atol=1e-12, equal_nan=True), (sid, key)
            for key in ("raw_records", "decoded_hourly_records", "raw_source999_visibility", "raw_au_present", "label_eligible"):
                assert replay[key] == row[key], (sid, key)
            assert pd.DatetimeIndex(replay_hourly.slot).equals(h)
            assert np.allclose(replay_hourly.fog, hourly.fog, rtol=0, atol=0, equal_nan=True), sid
            # CSV round-trip may change pandas object/string storage dtype;
            # compare exact text values, not an implementation dtype.
            assert replay_hourly.unknown_reason.eq(hourly.unknown_reason).all(), sid
            replay_rows.append(dict(STATION=sid, downloaded=True, replay="exact_raw_documented_labels_and_reasons",
                hourly_rows=len(hourly), raw_records=count))
        frames.append(d)
        qualities.append(pd.read_csv(folder / "source_quality_inventory.csv",
            dtype={"STATION": str, "field": str, "source": str, "quality": str}, keep_default_na=False))
        tokens.append(pd.read_csv(folder / "weather_token_inventory.csv", dtype=str, keep_default_na=False))
        reasons.append(pd.read_csv(folder / "unknown_reason_counts.csv", dtype={"STATION": str}, keep_default_na=False))
        print(json.dumps(dict(shard=shard, verified=True, raw_replayed=len(replay_rows), **actual_summary)), flush=True)
    d = pd.concat(frames, ignore_index=True).sort_values("STATION")
    source_report = source.support_report(d, sites)
    assert len(d) == 48 and annual_rows == 48 * 8760
    metadata = sites[["STATION", "station_name", "country", "history_begin", "history_end", "predictor_n"]]
    d = d.merge(metadata, on="STATION", validate="one_to_one")
    d["coverage_class"] = np.select([
        d.status.ne("ok"), d.ref_known.eq(0), ~d.ref_ok,
        d.sparse_known.lt(30)], ["retrieval_or_decode_failure", "no_known_reference_slots",
        "known_but_reference_coverage_or_months_insufficient", "reference_qualified_sparse_known_below30"],
        default="label_eligible")
    assert d.coverage_class.eq("label_eligible").eq(d.label_eligible).all()
    d["observed_reference_positive"] = d.ref_fog.gt(0)
    d["known_reference_zero_positive"] = d.ref_known.gt(0) & d.ref_fog.eq(0)
    q = pd.concat(qualities, ignore_index=True)
    t = pd.concat(tokens, ignore_index=True)
    u = pd.concat(reasons, ignore_index=True)
    month = pd.DataFrame(month_rows)
    for prefix, scope in (("sparse", "sparse3h"), ("ref", "reference3h")):
        grouped = month[month.scope.eq(scope)].groupby("STATION")
        aligned = d.set_index("STATION")
        for field in ("n", "known", "fog"):
            assert grouped[field].sum().eq(aligned[prefix + "_" + field]).all()
        assert grouped.month_at_half_known.sum().eq(aligned[prefix + "_months"]).all()
    nominal_reasons = []
    for (scope, reason), group in u.groupby(["scope", "reason"], sort=True):
        nominal_reasons.append(dict(scope=scope, reason=reason, count=int(group["count"].sum()),
            sites=int(group.STATION.nunique())))
    source_qc = []
    for (field, code, qc, supported, accepted), group in q.groupby(
            ["field", "source", "quality", "family_supported", "qc_accepted"], dropna=False, sort=True):
        source_qc.append(dict(field=str(field), source=str(code), quality=str(qc),
            family_supported=bool(supported), qc_accepted=str(accepted),
            rows=int(group.rows.sum()), sites=int(group.STATION.nunique())))
    names = {"site_diagnostics.csv": d, "raw_header_audit.csv": pd.DataFrame(headers),
        "monthly_slot_counts.csv": month, "source_quality_inventory.csv": q,
        "weather_token_inventory.csv": t, "unknown_reason_counts.csv": u,
        "raw_decoder_replay.csv": pd.DataFrame(replay_rows)}
    for name, frame in names.items():
        source.write_csv(frame, out / name)
    header_counts = pd.Series([r["canonical_header_sha256"] for r in headers]).value_counts().to_dict()
    screen_root = pathlib.Path(screen)
    screen_manifest = json.loads((screen_root / "input_manifest.json").read_text())
    for name, expected in screen_manifest["outputs"].items():
        source.verified_file(screen_root / name, expected, "screen " + name)
    screen = json.loads((screen_root / "summary.json").read_text())
    assert screen["source_plan_sha256"] == source.PLAN_SHA256
    assert screen["reference_support"] == source_report
    assert set(screen["new_fit_ids"]) == set(d.loc[d.label_eligible, "STATION"])
    assert screen["gate"] is False
    audit = dict(status="pass", version="V0.40", run_id=RUN_ID, commit=COMMIT,
        no_external_observation_requests=True, no_fits_or_predictions=True,
        plan_sha256=source.PLAN_SHA256, source_code_sha256=source.file_sha256(source.__file__),
        artifacts=receipts, shards=manifests, source_report=source_report,
        validation=dict(all48_identities_retained=True, all48_annual_grids=True,
            hourly_rows=annual_rows, raw_archives=len(headers), raw_bytes=raw_bytes,
            raw_records=raw_rows, all_zip_and_manifest_hashes=True,
            all_raw_sidecar_body_and_decoded_hashes=True, all_raw_header_row_widths=True,
            raw_header_variants=header_counts, all_original_body_decoder_replays=True,
            all_monthly_counts_replayed=True),
        coverage_classes=d.coverage_class.value_counts().to_dict(),
        endpoints_all48=endpoint_totals(d), endpoints_label_eligible=endpoint_totals(d[d.label_eligible]),
        regions=group_summary(d, "zone"), countries=group_summary(d, "country"),
        country_code_system="Frozen ISD history CTRY values; these are not assumed to be ISO codes.",
        failure_marginals=dict(download_or_decode_failures=int(d.status.ne("ok").sum()),
            reference_coverage_below_point7=int(d.ref_coverage.lt(.7).sum()),
            reference_months_below10=int(d.ref_months.lt(10).sum()),
            sparse_known_below30=int(d.sparse_known.lt(30).sum())),
        unknown_reason_counts=nominal_reasons, raw_source_quality_counts=source_qc,
        no_known_reference_sites=d.loc[d.ref_known.eq(0), ["STATION", "GHCN_ID", "station_name", "country", "zone",
            "raw_records", "raw_source999_visibility", "raw_au_present"]].to_dict("records"),
        reported_preweather_screen=dict(summary_sha256=source.file_sha256(screen_root / "summary.json"),
            manifest_sha256=source.file_sha256(screen_root / "input_manifest.json"),
            gate=screen["gate"], baseline_sites=screen["baseline_sites"],
            additions_label_eligible=screen["additions_label_eligible"],
            dense_support=screen["augmented_support"]["dense"],
            weather_stage_decision="skip_by_predeclared_source_support_gate",
            weather_skip_is_retrieval_failure=False),
        interpretation="48/48 archives were retrieved and decoded; this is not 48-site usable reference coverage. Twelve sites have no known reference outcomes, and zero fog labels there cannot be interpreted as fog absence. Coverage-qualified labels have21 sites across3 zones. The fixed downstream source screen fails its30-high-site requirement at28 despite6 high zones and19 dense-positive high sites. Weather is intentionally skipped by this source-support gate, not a weather retrieval failure.",
        outputs={name: source.file_sha256(out / name) for name in names})
    path = out / "source_readonly_audit.json"
    path.write_bytes(source.json_bytes(audit))
    print(json.dumps(dict(status="pass", path=str(path), sha256=source.file_sha256(path),
        **source.count_support(d), coverage_classes=audit["coverage_classes"],
        endpoints_all48=audit["endpoints_all48"], endpoints_eligible=audit["endpoints_label_eligible"],
        raw_records=raw_rows, raw_bytes=raw_bytes, hourly_rows=annual_rows), indent=2), flush=True)


def classify_unknown_slots(shards, plan, output):
    root, out = pathlib.Path(shards), pathlib.Path(output)
    p, sites = source.read_plan(pathlib.Path(plan))
    lookup = sites.set_index("STATION", drop=False)
    rows = []
    h = source.hours(2019)
    fields = set(TIME + ["Latitude", "Longitude", "Elevation", "LATITUDE", "LONGITUDE", "ELEVATION"] +
        ["visibility" + suffix for suffix in ("", "_Report_Type", "_Source_Station_ID", "_Source_Code", "_Quality_Code")])
    for shard in range(4):
        folder = root / f"shard_{shard}"
        refs = source.reference_frame(folder / "reference_sites.csv.gz").set_index("STATION")
        for pro in json.loads((folder / "provenance.json").read_text()):
            sid = pro["STATION"]
            r = lookup.loc[sid].to_dict()
            ref = refs.loc[sid]
            hourly = source.read_csv(folder / "decoded" / pro["decoded_archive"])
            raw = gzip.decompress((folder / "raw" / pro["archive"]).read_bytes())
            assert source.digest(raw) == pro["sha256"]
            d = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False,
                usecols=lambda col: col.strip() in fields, low_memory=False)
            d.columns = d.columns.str.strip()
            d = d.rename(columns={"Latitude": "LATITUDE", "Longitude": "LONGITUDE", "Elevation": "ELEVATION"})
            d["time"] = pd.to_datetime({key.lower(): pd.to_numeric(d[key], errors="coerce") for key in TIME}, utc=True, errors="coerce")
            d["slot"] = d.time.dt.round("h")
            offset = (d.time - d.slot).abs().dt.total_seconds() / 60
            d = d[offset.le(20) & d.slot.dt.year.eq(2019)].copy()
            d["visibility_present"] = d.visibility.ne("")
            d["routine_visibility"] = d.visibility_present & d.visibility_Report_Type.isin(ROUTINE)
            xyz = d[source.GEO].apply(pd.to_numeric, errors="coerce")
            geometry = ((xyz.LATITUDE - r["LATITUDE"]).abs().le(.001) &
                ((xyz.LONGITUDE - r["LONGITUDE"] + 180) % 360 - 180).abs().le(.001) &
                (xyz.ELEVATION - r["ELEVATION"]).abs().le(10))
            d["routine_geometry"] = d.routine_visibility & geometry
            kind = d.visibility_Source_Station_ID.map(lambda value: source_kind(value, sid, r["aliases_2019"]))
            d["routine_verified_identity"] = d.routine_geometry & kind.notna()
            d["routine_verified_source"] = d.routine_verified_identity & d.visibility_Source_Code.eq(kind.map(EXPECTED_SOURCE))
            grouped = d.groupby("slot")
            counts = grouped.size().reindex(h, fill_value=0)
            flags = grouped[["visibility_present", "routine_visibility", "routine_geometry",
                "routine_verified_identity", "routine_verified_source"]].any().reindex(h, fill_value=False)
            reason = hourly.unknown_reason.astype(object).copy()
            reason.loc[hourly.fog.eq(0)] = "known_negative"
            reason.loc[hourly.fog.eq(1)] = "known_positive"
            generic = hourly.unknown_reason.eq("no_supported_routine_report").to_numpy()
            # The first available diagnostic stage defines one mutually
            # exclusive category per already-unknown nominal hour.
            split = np.select([
                counts.to_numpy() == 0,
                ~flags.visibility_present.to_numpy(),
                ~flags.routine_visibility.to_numpy(),
                ~flags.routine_geometry.to_numpy(),
                ~flags.routine_verified_identity.to_numpy(),
                ~flags.routine_verified_source.to_numpy()],
                ["no_raw_report_within20min", "raw_reports_without_visibility_value",
                 "raw_visibility_without_routine_report_type", "routine_visibility_geometry_mismatch",
                 "routine_visibility_identity_unverified", "routine_visibility_source_code_conflict"],
                default="unexpected_missing_supported_candidate")
            assert not np.any(generic & (split == "unexpected_missing_supported_candidate")), sid
            reason.loc[generic] = split[generic]
            for prefix, scope in (("sparse", "sparse3h"), ("ref", "reference3h")):
                selected = reason[hourly[scope]]
                counter = selected.value_counts().to_dict()
                assert sum(counter.values()) == ref[prefix + "_n"]
                assert counter.get("known_positive", 0) == ref[prefix + "_fog"]
                assert counter.get("known_positive", 0) + counter.get("known_negative", 0) == ref[prefix + "_known"]
                for label, count in sorted(counter.items()):
                    rows.append(dict(STATION=sid, GHCN_ID=r["GHCN_ID"], country=r["country"], zone=r["zone"],
                        label_eligible=bool(ref.label_eligible), scope=scope, reason=label, count=int(count)))
        print(json.dumps(dict(shard=shard, nominal_reason_records=len(rows))), flush=True)
    table = pd.DataFrame(rows)
    table_path = out / "disjoint_nominal_slot_reasons.csv"
    source.write_csv(table, table_path)
    summary = {}
    for name, subset in (("all48", table), ("eligible21", table[table.label_eligible]),
                         ("excluded27", table[~table.label_eligible])):
        scopes = {}
        for scope, group in subset.groupby("scope", sort=True):
            counts = {reason: int(value) for reason, value in group.groupby("reason")["count"].sum().items()}
            known = counts.get("known_negative", 0) + counts.get("known_positive", 0)
            scopes[scope] = dict(nominal=int(group["count"].sum()), known=known,
                unknown=int(group["count"].sum()) - known, disjoint_counts=counts)
        summary[name] = scopes
    result = dict(status="pass", raw_bodies_read_only=True, labels_changed=False,
        method="Every existing nominal night slot receives one category. Known labels remain unchanged. Explicit frozen decoder reasons remain unchanged. Only no_supported_routine_report is split using the archived raw rows within the same rounded-hour plus/minus20-minute lattice: no raw row; rows with no visibility value; visibility values but no routine visibility report type; then geometry/identity/source-code filters. These are archive/measurement diagnostics, not physical fog absence.",
        unit="mutually exclusive nominal night slots, not raw report records",
        scopes=summary, output_sha256=source.file_sha256(table_path))
    summary_path = out / "disjoint_reason_summary.json"
    summary_path.write_bytes(source.json_bytes(result))
    site_path = out / "site_diagnostics.csv"
    site = source.read_csv(site_path)
    site = site.drop(columns=[key for key in site if key.startswith("ref_reason_")])
    dense = table[table.scope.eq("reference3h")].pivot_table(index="STATION", columns="reason", values="count", aggfunc="sum", fill_value=0)
    dense.columns = ["ref_reason_" + str(key) for key in dense.columns]
    site = site.merge(dense, left_on="STATION", right_index=True, how="left", validate="one_to_one")
    source.write_csv(site, site_path)
    audit_path = out / "source_readonly_audit.json"
    audit = json.loads(audit_path.read_text())
    audit["disjoint_nominal_slot_diagnostics"] = result
    audit["outputs"].update({path.name: source.file_sha256(path) for path in (table_path, summary_path, site_path)})
    audit_path.write_bytes(source.json_bytes(audit))
    print(json.dumps(dict(status="pass", summary=result, audit_sha256=source.file_sha256(audit_path)), indent=2), flush=True)


def verify_saved(output, plan):
    """Check the compact saved evidence; no original-response replay is run."""
    out = pathlib.Path(output)
    path = out / "source_readonly_audit.json"
    audit = json.loads(path.read_text())
    if (audit.get("status") != "pass" or audit.get("commit") != COMMIT or
            audit.get("run_id") != RUN_ID or audit.get("plan_sha256") != source.PLAN_SHA256):
        raise ValueError("locked V040 audit identity")
    for name, expected in audit["outputs"].items():
        if pathlib.PurePosixPath(name).name != name:
            raise ValueError("compact audit output path")
        source.verified_file(out / name, expected, "compact audit " + name)
    _, sites = source.read_plan(plan)
    d = source.read_csv(out / "site_diagnostics.csv")
    if source.support_report(d, sites) != audit["source_report"]:
        raise ValueError("compact source support replay")
    diagnostics = json.loads((out / "disjoint_reason_summary.json").read_text())
    if audit.get("disjoint_nominal_slot_diagnostics") != diagnostics:
        raise ValueError("disjoint reason summary identity")
    table = source.read_csv(out / "disjoint_nominal_slot_reasons.csv")
    if source.file_sha256(out / "disjoint_nominal_slot_reasons.csv") != diagnostics["output_sha256"]:
        raise ValueError("disjoint reason table identity")
    for name, subset in (("all48", table), ("eligible21", table[table.label_eligible]),
                         ("excluded27", table[~table.label_eligible])):
        for scope, group in subset.groupby("scope", sort=True):
            counts = {reason: int(value) for reason, value in group.groupby("reason")["count"].sum().items()}
            expected = diagnostics["scopes"][name][scope]
            known = counts.get("known_negative", 0) + counts.get("known_positive", 0)
            if (counts != expected["disjoint_counts"] or sum(counts.values()) != expected["nominal"] or
                    known != expected["known"] or sum(counts.values()) - known != expected["unknown"]):
                raise ValueError("mutually exclusive nominal-slot counts")
    print(json.dumps(dict(status="pass", mode="verify_saved_compact_outputs", raw_replayed=False,
        audit_sha256=source.file_sha256(path), sites=len(d), outputs=len(audit["outputs"]))), flush=True)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("all", "raw", "reasons", "verify"), default="all")
    parser.add_argument("--shards", help="Parent of shard_0..3, ZIPs and download receipts")
    parser.add_argument("--screen", help="Frozen source-screen artifact directory")
    parser.add_argument("--plan", default=str(pathlib.Path(__file__).resolve().parents[1] /
        "docs/evidence/ML_V0_40_high_source_plan.json"))
    parser.add_argument("--out", required=True, help="Audit output directory")
    args = parser.parse_args()
    if args.mode in ("all", "raw", "reasons") and not args.shards:
        parser.error("--shards is required for raw/reasons/all")
    if args.mode in ("all", "raw") and not args.screen:
        parser.error("--screen is required for raw/all")
    if args.mode in ("all", "raw"):
        raw_audit(args.shards, args.plan, args.screen, args.out)
    if args.mode in ("all", "reasons"):
        classify_unknown_slots(args.shards, args.plan, args.out)
    if args.mode in ("all", "reasons", "verify"):
        verify_saved(args.out, args.plan)


if __name__ == "__main__":
    main()
