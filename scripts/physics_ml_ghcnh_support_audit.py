"""Reproduce the completed V0.37 observation-support diagnosis offline.

Read frozen plan/reference/shard artifacts. No observation download, decoder
change, station substitution, model fitting, or new selection occurs here.
Raw-record and nominal-hour counts have different denominators and are reported
separately. Missing-hour attribution uses the unchanged +/-20 minute window.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import pathlib
import re

import numpy as np
import pandas as pd

from scripts.physics_ml_ghcnh_temporal_reference import (
    GATES, YEAR, SHARDS, read_plan, metadata_inputs, support_report,
)

STRING_COLUMNS = {"STATION": str, "GHCN_ID": str, "zone": str, "block": str}
HOUR_REASONS = ["no_raw_record_within_20min", "geometry_mismatch", "missing_visibility",
                "nonroutine_visibility_only", "unsupported_visibility_source", "unverified_source_identity"]
SOURCE_CODES = {"ISD": "343", "WMO": "220", "ICAO": "223"}
RAW_FIELDS = {"Year", "Month", "Day", "Hour", "Minute", "Latitude", "Longitude", "Elevation",
    "LATITUDE", "LONGITUDE", "ELEVATION", "visibility", "visibility_Report_Type",
    "visibility_Source_Code", "visibility_Source_Station_ID"}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    return json.loads(pathlib.Path(path).read_text())


def load_inputs(root, refs, shards):
    _, plan = read_plan(root)
    _, _, hashes = metadata_inputs(root)
    if len(plan) != 501:
        raise ValueError("completed V0.37 expected 501 planned sites")
    reference_manifest = read_json(refs / "input_manifest.json")
    if any(reference_manifest[k] != hashes[k] for k in hashes) or reference_manifest["gates"] != GATES:
        raise ValueError("reference frozen input manifest")
    reference = pd.read_csv(refs / "reference_sites.csv.gz", dtype=STRING_COLUMNS)
    if len(reference) != 501 or reference.STATION.duplicated().any() or set(reference.STATION) != set(plan.STATION):
        raise ValueError("501-site reference denominator")
    report = support_report(reference, plan)
    if report != read_json(refs / "summary.json"):
        raise ValueError("reference support report replay")
    shard_paths = {}
    for path in sorted(shards.glob("*/input_manifest.json")):
        manifest = read_json(path)
        if "shard" not in manifest:
            continue
        shard = manifest["shard"]
        if shard in shard_paths or shard not in range(SHARDS) or manifest.get("shards") != SHARDS:
            raise ValueError("duplicate or unknown shard manifest")
        if (manifest["year"] != YEAR or manifest["gates"] != GATES or
                any(manifest[k] != hashes[k] for k in hashes)):
            raise ValueError("shard frozen input manifest")
        shard_paths[shard] = path.parent
    if set(shard_paths) != set(range(SHARDS)):
        raise ValueError("four completed acquisition shards required")
    rows, reasons, sources, provenance = [], [], [], {}
    inputs = {"reference_sites": sha256((refs / "reference_sites.csv.gz").read_bytes()),
              "reference_summary": sha256((refs / "summary.json").read_bytes())}
    for shard, path in sorted(shard_paths.items()):
        expected = set(plan.sort_values("STATION").iloc[shard::SHARDS].STATION)
        d = pd.read_csv(path / "reference_sites.csv.gz", dtype=STRING_COLUMNS)
        if d.STATION.duplicated().any() or set(d.STATION) != expected:
            raise ValueError("shard acquisition denominator")
        rows.append(d)
        reason = pd.read_csv(path / "unknown_reason_counts.csv", dtype={"STATION": str})
        source = pd.read_csv(path / "source_quality_inventory.csv",
            dtype={"STATION": str, "quality": str, "source": str}, keep_default_na=False)
        if not set(reason.STATION) <= expected or not set(source.STATION) <= expected:
            raise ValueError("diagnostic stations outside shard")
        reasons.append(reason); sources.append(source)
        pro = read_json(path / "provenance.json")
        if len(pro) != len(expected) or {r["STATION"] for r in pro} != expected:
            raise ValueError("raw provenance station denominator")
        for r in pro:
            provenance[r["STATION"]] = (path, r)
        inputs[f"shard_{shard}"] = {name: sha256((path / name).read_bytes()) for name in
            ("input_manifest.json", "reference_sites.csv.gz", "unknown_reason_counts.csv",
             "source_quality_inventory.csv", "provenance.json")}
    combined = pd.concat(rows, ignore_index=True).sort_values("STATION").reset_index(drop=True)
    ordered = reference.sort_values("STATION").reset_index(drop=True)
    pd.testing.assert_frame_equal(combined, ordered, check_dtype=False, check_exact=False, rtol=0, atol=1e-10)
    reason = pd.concat(reasons, ignore_index=True).merge(reference[["STATION", "band", "ref_ok"]],
        on="STATION", validate="many_to_one")
    source = pd.concat(sources, ignore_index=True).merge(reference[["STATION", "band", "ref_ok"]],
        on="STATION", validate="many_to_one")
    for band, g in reference.groupby("band"):
        recorded = reason[reason.band.eq(band) & reason.scope.eq("reference_hours")]["count"].sum()
        if int(recorded) != int(g.ref_n.sum()):
            raise ValueError("nominal-hour diagnostic denominator")
    return reference, reason, source, provenance, dict(frozen_inputs=hashes, artifact_inputs=inputs), report


def band_diagnostics(reference):
    result = {}
    for band, g in reference.groupby("band"):
        n, known, fog = int(g.ref_n.sum()), int(g.ref_known.sum()), int(g.ref_fog.sum())
        a = g[g.ref_ok]
        result[str(band)] = dict(planned=len(g), retrieved=int(g.status.eq("ok").sum()), dense=len(a),
            dense_zones=int(a.zone.nunique()), dense_positive=int(a.ref_fog.gt(0).sum()),
            annual_coverage_pass=int(g.ref_coverage.ge(.7).sum()), monthly_coverage_pass=int(g.ref_months.ge(10).sum()),
            fail_annual_only=int((g.ref_coverage.lt(.7) & g.ref_months.ge(10)).sum()),
            fail_months_only=int((g.ref_coverage.ge(.7) & g.ref_months.lt(10)).sum()),
            fail_both=int((g.ref_coverage.lt(.7) & g.ref_months.lt(10)).sum()),
            no_known_hours=int(g.ref_known.eq(0).sum()), night_reference_hours=n,
            known_hours=known, unknown_hours=n-known, pooled_known_fraction=known/n,
            coverage_quantiles={str(k): float(v) for k, v in g.ref_coverage.quantile([0, .25, .5, .75, 1]).items()},
            months_at_half_known_counts={str(k): int(v) for k, v in g.ref_months.value_counts().sort_index().items()},
            recorded_positive_hours=fog, unrestricted_lower=fog/n, unrestricted_upper=(fog+n-known)/n,
            dense_known_fraction=float(a.ref_known.sum()/a.ref_n.sum()) if len(a) else None,
            dense_ref_n=int(a.ref_n.sum()), dense_ref_known=int(a.ref_known.sum()), dense_ref_fog=int(a.ref_fog.sum()))
    return result


def source_diagnostics(reason, source):
    result = {}
    for band in (0, 1, 2):
        section = {}
        for group, mask in [("all", reason.band.eq(band)), ("ineligible", reason.band.eq(band) & ~reason.ref_ok)]:
            r = reason[mask]
            section[group] = {scope: {str(k): int(v) for k, v in
                q.groupby("reason")["count"].sum().sort_values(ascending=False).items()} for scope, q in r.groupby("scope")}
        s = source[source.band.eq(band) & source.field.eq("visibility")]
        section["visibility_sources"] = {str(k): int(v) for k, v in s.groupby("source").rows.sum().sort_values(ascending=False).items()}
        section["visibility_source_qc"] = [dict(source=str(sc), quality=str(qc), rows=int(n))
            for (sc, qc), n in s.groupby(["source", "quality"]).rows.sum().sort_values(ascending=False).items()]
        h = reason[reason.band.eq(band) & reason.scope.eq("raw_records") & reason.reason.eq("unsupported_visibility_source")]
        section["unsupported_visibility_source_raw_by_month"] = {str(k): int(v) for k, v in h.groupby("month")["count"].sum().items()}
        result[str(band)] = section
    return result


def missing_hours_one(r, provenance):
    sid = r["STATION"]
    path, pro = provenance[sid]
    if pro["GHCN_ID"] != r["GHCN_ID"] or pro["year"] != YEAR or pro["status"] != "ok":
        raise ValueError("completed raw provenance identity")
    decoded = pd.read_csv(path / "decoded" / f"{sid}_{YEAR}.csv.gz", usecols=["slot", "reference", "unknown_reason"])
    time = pd.to_datetime(decoded.slot, utc=True)
    if time.duplicated().any() or len(decoded) != 8760 or not time.dt.year.eq(YEAR).all():
        raise ValueError("decoded annual hour identity")
    if int(decoded.reference.sum()) != int(r["ref_n"]):
        raise ValueError("decoded reference-hour denominator")
    target = pd.DatetimeIndex(time[decoded.reference & decoded.unknown_reason.eq("no_supported_routine_report")])
    if not len(target):
        return dict(STATION=sid, eligible=bool(r["ref_ok"]), total=0)
    archive = pathlib.Path(pro["archive"])
    if archive.name != str(archive):
        raise ValueError("unexpected raw archive path")
    raw = gzip.decompress((path / "raw" / archive).read_bytes())
    if sha256(raw) != pro["sha256"] or len(raw) != pro["bytes"]:
        raise ValueError("raw response checksum mismatch")
    d = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False,
        usecols=lambda x: x.strip() in RAW_FIELDS, low_memory=False)
    d.columns = d.columns.str.strip()
    d = d.rename(columns={"Latitude": "LATITUDE", "Longitude": "LONGITUDE", "Elevation": "ELEVATION"})
    t = pd.to_datetime({k.lower(): pd.to_numeric(d[k], errors="coerce") for k in
        ("Year", "Month", "Day", "Hour", "Minute")}, utc=True, errors="coerce")
    slot = t.dt.round("h")
    off = (t-slot).abs().dt.total_seconds()/60
    near = t.notna() & off.le(20) & slot.dt.year.eq(YEAR)
    xyz = d[["LONGITUDE", "LATITUDE", "ELEVATION"]].apply(pd.to_numeric, errors="coerce")
    geom = ((xyz.LATITUDE-r["LATITUDE"]).abs().le(.001) &
            ((xyz.LONGITUDE-r["LONGITUDE"]+180) % 360-180).abs().le(.001) &
            (xyz.ELEVATION-r["ELEVATION"]).abs().le(10))
    def kind(value):
        s = str(value).strip()
        if re.fullmatch(r"\d{6}-?\d{5}", s) and s.replace("-", "") == sid:
            return "ISD"
        return pro["aliases"].get(s)
    k = d.visibility_Source_Station_ID.map(kind)
    masks = [near, near & geom, near & geom & d.visibility.ne(""),
             near & geom & d.visibility.ne("") & d.visibility_Report_Type.isin(["FM12", "FM15"])]
    masks.append(masks[-1] & d.visibility_Source_Code.isin(SOURCE_CODES.values()))
    masks.append(masks[-1] & k.notna() & d.visibility_Source_Code.eq(k.map(SOURCE_CODES)))
    remaining = np.ones(len(target), dtype=bool)
    answer = dict(STATION=sid, eligible=bool(r["ref_ok"]), total=len(target))
    for label, mask in zip(HOUR_REASONS, masks):
        present = target.isin(pd.DatetimeIndex(slot[mask]))
        answer[label] = int((remaining & ~present).sum())
        remaining &= present
    answer["unexplained"] = int(remaining.sum())
    if sum(answer[k] for k in HOUR_REASONS+["unexplained"]) != len(target):
        raise ValueError("missing-hour attribution denominator")
    return answer


def missing_hour_diagnostics(reference, provenance, reasons):
    high = reference[reference.band.eq(2)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(lambda r: missing_hours_one(r, provenance), high.to_dict("records")))
    d = pd.DataFrame(rows).fillna(0)
    fields = [x for x in d if x not in ("STATION", "eligible")]
    result = {}
    for key, group in [("all", d), ("eligible", d[d.eligible]), ("ineligible", d[~d.eligible])]:
        result[key] = dict(sites=len(group), **{k: int(group[k].sum()) for k in fields})
    expected = int(reasons[reasons.band.eq(2) & reasons.scope.eq("reference_hours") &
        reasons.reason.eq("no_supported_routine_report")]["count"].sum())
    if result["all"]["total"] != expected or result["all"]["unexplained"]:
        raise ValueError("high reference missing hours not fully reconciled")
    return result, d


def run(root, refs, shards, out):
    root, refs, shards, out = map(pathlib.Path, (root, refs, shards, out))
    out.mkdir(parents=True, exist_ok=True)
    reference, reason, source, provenance, inputs, report = load_inputs(root, refs, shards)
    bands = band_diagnostics(reference)
    sources = source_diagnostics(reason, source)
    missing, sites = missing_hour_diagnostics(reference, provenance, reason)
    for name, result in [("reference_band_diagnostics.json", bands), ("reference_source_diagnostics.json", sources),
                         ("high_missing_hour_decomposition.json", missing)]:
        (out / name).write_text(json.dumps(result, indent=2, allow_nan=False))
    sites.to_csv(out / "high_missing_hour_decomposition.csv", index=False)
    audit = dict(status="retrospective_observation_support_diagnosis", run_id=49182455640,
        reference_artifact_id=16705036701, planned=len(reference), four_shards_verified=True,
        frozen_gate=report["gate"], gate_checks=report["checks"], inputs=inputs,
        note="Source inventory and raw first-block reasons count records. Missing-hour decomposition counts nominal reference hours only, in a mutually exclusive first-failure sequence. No +/-20 minute record does not prove absence of reports at other times. No selection, decoder, gate or model was changed.")
    (out / "audit_validation.json").write_text(json.dumps(audit, indent=2, allow_nan=False))
    print(json.dumps(dict(status=audit["status"], planned=len(reference), high_sites=missing["all"]["sites"],
        high_missing_hours=missing["all"]["total"], unexplained=missing["all"]["unexplained"], gate=report["gate"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "refs", "shards", "out"):
        parser.add_argument("--"+key, required=True)
    run(**vars(parser.parse_args()))
