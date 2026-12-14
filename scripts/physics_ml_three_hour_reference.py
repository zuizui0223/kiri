"""V0.38: a separately declared, retrospective three-hour report reference.

The source contrast uses the SAME 2019 decoder and UTC cadence on either side
of the 48 sampled dates. Event-predictor features retain the old six-hour,
192-slot weather calendar. Original V0.27 sparse labels and hourly references
are provenance checks, not the new sparse training outcome.

The target reuses already-opened V0.37 decoded labels. Its failed hourly gate
remains failed. Source ISD and target GHCNh have different decoder policies;
this module does not claim to remove that archive/measurement difference.
No event predictions or model fitting occur in this module.
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import io
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd

from scripts import global_visibility as gv
from scripts.fresh_global_calendar import blocks, outside, zones
from scripts.physics_ml_ghcnh_documented_bridge import freeze_download, hours, ref_summary
from scripts.physics_ml_ghcnh_temporal_reference import (
    GATES, META_FIELDS, frequency_bounds, metadata_inputs, query_frame,
    read_plan, support_report,
)
from kiri.satellite_metrics import solar_elevation

SOURCE_YEAR = 2019
TARGET_YEAR = 2025
SHARDS = 4
CADENCE_HOURS = 3
SOURCE_DECODER = "legacy_isd_v027"
TARGET_DECODER = "ghcnh_documented_v035"
SOURCE_STATUS = "three_hour_2019_source_acquisition"
TARGET_STATUS = "retrospective_three_hour_2025_reference_support"
GEO = ["LONGITUDE", "LATITUDE", "ELEVATION"]
KEYS = ["STATION", "slot"]
SOURCE_FIELDS = ["STATION", "year", "block", "zone"] + GEO + ["band"]
LABEL_DESIGN = dict(
    cadence_hours=3, utc_hour_remainder=0, night_solar_elevation_max=-5,
    sampled_utc_dates="months 1..12; days 1,8,15,22",
    sparse="all three-hour night slots ON the 48 sampled UTC dates",
    reference="all three-hour night slots OFF the 48 sampled UTC dates",
    predictor_calendar="unchanged six-hour 192-slot weather calendar",
)
SOURCE_INPUT_SHA256 = {
    "source_plan": "70afd5a682b06a6f3acec255f2dc440f14c4e448da0d7b774b2d903e8efe940a",
    "source_predictors": "3a443415e5e4971ce6a779f4bf10a277ca3c1d8eec3e603154382ca721ca8635",
    "legacy_sparse_labels": "5d55d5145a720a524779f929e4dc86a8da79f7e5658f3999547b199b56c8d280",
    "legacy_hourly_reference": "a0ebc04477971f69f03b23f9a664d5b2fd21a13ebc925b2d72933a84046982da",
    "legacy_summary": "1212980cbffecf72d6dd3d769ebf3bf455a1772b91af5823b1eac2ffc6211338",
}
TARGET_INPUT_SHA256 = {
    "target_plan": "a056aaf9780a76b862208876782b8a8aa675ecaf761f003311b48235d631d09e",
    "target_reference": "4fae403e5689feef1c564b3dbea02fc95bd26708fe7b07d560eec5a7f335d3c3",
    "target_summary": "91236b585c293e6ad667bb66fe3966f307715ff14015181a4f4dfa0446d30ff2",
    "target_reference_manifest": "0dee72e1074f8e01f561a579f99096c4beca7e3b7c0a099acafecc16f3496e0b",
    # Canonical JSON of {STATION: SHA256(original decoded CSV.gz)}, sorted keys.
    "target_decoded_inventory": "0864069d92594e6bdb95b12e9f80b044994db6ab41967618829409365f805474",
}
COUNT_FIELDS = ["n", "known", "fog", "months"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path):
    return digest(pathlib.Path(path).read_bytes())


def inventory_digest(inventory):
    return digest(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode())


def verified_file(path, expected, key):
    raw = pathlib.Path(path).read_bytes()
    if digest(raw) != expected:
        raise ValueError("frozen input hash mismatch: " + key)
    return raw


def read_csv(path, **kwargs):
    d = pd.read_csv(path, dtype={"STATION": str, "GHCN_ID": str, "block": str, "zone": str}, **kwargs)
    for key in ("slot", "time"):
        if key in d:
            d[key] = pd.to_datetime(d[key], utc=True, errors="raise")
    return d


def write_csv(frame, path):
    """Deterministic bytes make the derived output manifest reproducible."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = frame.to_csv(index=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=0) if path.suffix == ".gz" else raw)


def schedule(year):
    return pd.DatetimeIndex([pd.Timestamp(year=year, month=m, day=d, hour=h, tz="UTC")
        for m in range(1, 13) for d in (1, 8, 15, 22) for h in (0, 6, 12, 18)])


def masks(h, lon, lat, days):
    night = np.asarray(solar_elevation(h, lon, lat) <= -5)
    cadence = np.asarray(h.hour % CADENCE_HOURS == 0)
    on_days = np.asarray(h.normalize().isin(days))
    return night & cadence & on_days, night & cadence & ~on_days


def mask_summary(h, values, mask, prefix):
    values, mask = np.asarray(values, dtype=float), np.asarray(mask, dtype=bool)
    if values.shape != (len(h),) or mask.shape != values.shape:
        raise ValueError("reference lattice shape")
    if not np.isin(values[~np.isnan(values)], [0., 1.]).all():
        raise ValueError("nonbinary decoded label")
    n = int(mask.sum())
    known = int(np.isfinite(values[mask]).sum())
    fog = int(np.nansum(values[mask]))
    months = sum(bool(m.any() and np.isfinite(values[m]).mean() >= .5)
                 for m in (mask & (h.month == month) for month in range(1, 13)))
    lower, upper = frequency_bounds(n, known, fog)
    result = dict(n=n, known=known, fog=fog, rate=fog / known if known else np.nan,
        coverage=known / n if n else 0., months=int(months),
        ok=bool(n and known / n >= .7 and months >= 10), lower=lower, upper=upper)
    return {prefix + "_" + key: value for key, value in result.items()}


def three_hour_summaries(h, values, lon, lat, days):
    sparse, reference = masks(h, lon, lat, days)
    return dict(**mask_summary(h, values, sparse, "sparse"),
                **mask_summary(h, values, reference, "ref"))


def compare_summary(actual, expected, prefix="ref"):
    """Exact integer/boolean replay, with only CSV roundoff in derived ratios."""
    for suffix in COUNT_FIELDS:
        key = prefix + "_" + suffix
        if actual[key] != expected[key]:
            raise ValueError("legacy hourly reference replay: " + key)
    if bool(actual[prefix + "_ok"]) != bool(expected[prefix + "_ok"]):
        raise ValueError("legacy hourly reference replay: " + prefix + "_ok")
    for suffix in ("rate", "coverage"):
        key = prefix + "_" + suffix
        if not np.isclose(actual[key], expected[key], rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("legacy hourly reference replay: " + key)


def validate_source_manifest(manifest, shard=None):
    if (manifest.get("status") != SOURCE_STATUS or manifest.get("year") != SOURCE_YEAR or
            manifest.get("cadence_hours") != CADENCE_HOURS or manifest.get("shards") != SHARDS or
            manifest.get("decoder") != SOURCE_DECODER or manifest.get("label_design") != LABEL_DESIGN or
            manifest.get("inputs") != SOURCE_INPUT_SHA256 or
            manifest.get("legacy_raw_byte_identity_available") is not False):
        raise ValueError("three-hour source input manifest")
    if shard is not None and (type(shard) is not int or shard not in range(SHARDS) or manifest.get("shard") != shard):
        raise ValueError("three-hour source shard manifest")


def validate_target_manifest(manifest):
    if (manifest.get("status") != TARGET_STATUS or manifest.get("year") != TARGET_YEAR or
            manifest.get("cadence_hours") != CADENCE_HOURS or manifest.get("decoder") != TARGET_DECODER or
            manifest.get("label_design") != LABEL_DESIGN or manifest.get("inputs") != TARGET_INPUT_SHA256 or
            manifest.get("original_hourly_gate") is not False or
            manifest.get("target_labels_previously_seen") is not True):
        raise ValueError("three-hour target input manifest")
    decoded = manifest.get("decoded_sha256", {})
    if len(decoded) != 501 or inventory_digest(decoded) != TARGET_INPUT_SHA256["target_decoded_inventory"]:
        raise ValueError("three-hour target decoded inventory")


def verify_outputs(root, manifest):
    outputs = manifest.get("outputs", {})
    if not outputs or "reference_sites.csv.gz" not in outputs or "summary.json" not in outputs:
        raise ValueError("missing derived output hashes")
    for name, expected in outputs.items():
        if pathlib.PurePosixPath(name).name != name:
            raise ValueError("invalid derived output filename")
        verified_file(pathlib.Path(root) / name, expected, name)


def read_source_inputs(source, frozen):
    source, frozen = pathlib.Path(source) / str(SOURCE_YEAR), pathlib.Path(frozen)
    paths = dict(source_plan=source / "plan.json", source_predictors=source / "predictors.csv.gz",
        legacy_sparse_labels=source / "sparse_labels.csv.gz", legacy_hourly_reference=frozen / "source_reference.csv.gz",
        legacy_summary=frozen / "summary.json")
    raw = {key: verified_file(path, SOURCE_INPUT_SHA256[key], key) for key, path in paths.items()}
    p = json.loads(raw["source_plan"])
    if p["year"] != SOURCE_YEAR or not pd.DatetimeIndex(pd.to_datetime(p["schedule"], utc=True)).equals(schedule(SOURCE_YEAR)):
        raise ValueError("frozen source year/calendar")
    sites = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
        "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    sites["STATION"] = sites.STATION.astype(str)
    sites["year"] = SOURCE_YEAR
    sites["band"] = np.select([sites.ELEVATION.ge(1500), sites.ELEVATION.ge(500)], [2, 1], default=0)
    if len(sites) != 520 or sites.STATION.duplicated().any() or sites.block.duplicated().any():
        raise ValueError("all 520 frozen source stations required")
    if (not sites.STATION.str.fullmatch(r"\d{11}").all() or
            not sites.source_key.eq(str(SOURCE_YEAR) + "/" + sites.STATION + ".csv").all() or
            not np.isfinite(sites[GEO].to_numpy(float)).all() or
            not pd.Series(blocks(sites.LONGITUDE, sites.LATITUDE), index=sites.index).eq(sites.block).all() or
            not pd.Series(zones(sites.LONGITUDE, sites.LATITUDE), index=sites.index).eq(sites.zone).all()):
        raise ValueError("frozen source identity/geometry")
    sparse, legacy = read_csv(paths["legacy_sparse_labels"]), read_csv(paths["legacy_hourly_reference"])
    if (len(sparse), sparse.STATION.nunique(), int(sparse.fog.notna().sum()), int(sparse.fog.sum())) != (45019, 520, 16570, 155):
        raise ValueError("legacy sparse label counts")
    if sparse.duplicated(KEYS).any() or not sparse.slot.isin(schedule(SOURCE_YEAR)).all() or not sparse.fog.dropna().isin([0., 1.]).all():
        raise ValueError("legacy sparse label identity")
    if len(legacy) != 520 or legacy.STATION.duplicated().any() or set(legacy.STATION) != set(sites.STATION):
        raise ValueError("legacy hourly reference denominator")
    paired = sites.merge(legacy, on="STATION", validate="one_to_one", suffixes=("", "_old"))
    for key in GEO + ["year", "zone", "block"]:
        equal = (np.allclose(paired[key], paired[key + "_old"], rtol=0, atol=1e-10)
                 if key in GEO else paired[key].eq(paired[key + "_old"]).all())
        if not equal:
            raise ValueError("legacy source geometry: " + key)
    if not legacy.status.eq("ok").all() or int(legacy.sparse_replayed.sum()) != 45019:
        raise ValueError("legacy source acquisition/replay status")
    old_summary = json.loads(raw["legacy_summary"])
    if old_summary != dict(status="dense_source_support", planned=520, replayed=520, eligible=93, zones=23, positive=67, gate=True):
        raise ValueError("legacy source summary")
    manifest = dict(status=SOURCE_STATUS, year=SOURCE_YEAR, cadence_hours=CADENCE_HOURS, shards=SHARDS,
        decoder=SOURCE_DECODER, label_design=LABEL_DESIGN, inputs=dict(SOURCE_INPUT_SHA256),
        legacy_raw_byte_identity_available=False,
        provenance=dict(run_id=49086785560, plan_artifact_id=16664886907, frozen_artifact_id=16664024150),
        warning="Original V0.27 annual response bytes were not archived. New response bytes are captured now; exact sparse labels and all prior per-station hourly reference summaries must replay.")
    validate_source_manifest(manifest)
    return p, sites, sparse, legacy, manifest


def parse_legacy_bytes(raw, key, stratum, year=SOURCE_YEAR):
    """The pure parsing portion of global_visibility.process, in its old order.

    Report tie-breaking precedes label QC. Invalid MW/AW tokens are discarded
    exactly as before; GHCNh's later rejection policy is not applied here.
    """
    d = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
    required = {"STATION", "DATE", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE", "VIS"}
    if not required <= set(d):
        raise ValueError("missing required CSV fields")
    n_raw = len(d)
    d = d[d.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    d["time"] = pd.to_datetime(d.DATE, utc=True, errors="coerce")
    d = d.dropna(subset=["time"])
    d["slot"] = d.time.dt.round("h")
    d["offset_minutes"] = (d.time - d.slot).abs().dt.total_seconds() / 60
    d = d[d.offset_minutes.le(20) & d.slot.dt.year.eq(year)].sort_values(
        ["offset_minutes", "time", "REPORT_TYPE"]).drop_duplicates(KEYS)
    for key0 in ("LATITUDE", "LONGITUDE", "ELEVATION"):
        d[key0] = pd.to_numeric(d[key0], errors="coerce")
    d = d[d.LATITUDE.between(-90, 90) & d.LONGITUDE.between(-180, 180)].copy()
    d["visibility_m"] = d.VIS.map(gv.visibility)
    weather = []
    for pattern in (r"MW[1-7]", r"AW[1-4]"):
        fields = [field for field in d if re.fullmatch(pattern, field)]
        codes = [[value for value in map(gv.code, row) if value is not None]
            for row in d[fields].itertuples(index=False, name=None)] if fields else [[] for _ in range(len(d))]
        weather.append(codes)
    manual, automated = weather
    d["fog"] = [gv.fog(value, mw, aw) for value, mw, aw in zip(d.visibility_m, manual, automated)]
    d["manual_weather_codes"] = [";".join(map(str, row)) for row in manual]
    d["automated_weather_codes"] = [";".join(map(str, row)) for row in automated]
    d["weather_code_available"] = [bool(mw or aw) for mw, aw in zip(manual, automated)]
    d["source_key"], d["sampling_stratum"] = key, stratum
    keep = ["STATION", "slot", "time", "offset_minutes", "LATITUDE", "LONGITUDE", "ELEVATION", "REPORT_TYPE",
            "visibility_m", "manual_weather_codes", "automated_weather_codes", "weather_code_available", "fog", "source_key", "sampling_stratum"]
    return d[keep], dict(raw_rows=n_raw, routine_hourly=len(d))


def legacy_hourly_frame(r, decoded, days):
    d = decoded[decoded.STATION.eq(r["STATION"])].copy()
    if d.duplicated(KEYS).any():
        raise ValueError("duplicate annual rows")
    geometry = ((d.LATITUDE - r["LATITUDE"]).abs().le(.001) &
        ((d.LONGITUDE - r["LONGITUDE"] + 180) % 360 - 180).abs().le(.001) &
        (d.ELEVATION - r["ELEVATION"]).abs().le(10))
    night = solar_elevation(d.slot.dt, d.LONGITUDE, d.LATITUDE) <= -5
    region = outside(d.LONGITUDE, d.LATITUDE)
    block = np.asarray(blocks(d.LONGITUDE, d.LATITUDE), str) == r["block"]
    d["geometry_ok"], d["night_at_report_geometry"], d["outside_region_ok"], d["block_ok"] = geometry, night, region, block
    d["fog_before_station_filters"] = d.fog
    d["fog"] = d.fog.where(geometry & night & region & block)
    h = hours(SOURCE_YEAR)
    if (h.get_indexer(d.slot) < 0).any():
        raise ValueError("annual lattice")
    full = d.set_index("slot").reindex(h)
    full.index.name = "slot"
    full["STATION"] = r["STATION"]
    full["night"] = solar_elevation(h, r["LONGITUDE"], r["LATITUDE"]) <= -5
    full["legacy_reference"] = full.night & ~h.normalize().isin(days)
    full["legacy_sampled"] = full.night & h.isin(schedule(SOURCE_YEAR))
    full["sparse3h"], full["reference3h"] = masks(h, r["LONGITUDE"], r["LATITUDE"], days)
    return full.reset_index()


def source_station_reference(r, hourly, sparse, legacy, days):
    h = hours(SOURCE_YEAR)
    if not pd.DatetimeIndex(hourly.slot).equals(h) or not hourly.STATION.eq(r["STATION"]).all():
        raise ValueError("source decoded annual identity")
    values = hourly.fog.to_numpy(float)
    indices = h.get_indexer(sparse.slot)
    if ((indices < 0).any() or sparse.duplicated(KEYS).any() or not sparse.STATION.eq(r["STATION"]).all() or
            not np.allclose(values[indices], sparse.fog, rtol=0, atol=0, equal_nan=True)):
        raise ValueError("sparse exact label replay")
    original = ref_summary(h, values, r["LONGITUDE"], r["LATITUDE"], days)
    compare_summary(original, legacy)
    if len(sparse) != int(legacy["sparse_replayed"]):
        raise ValueError("legacy sparse replay denominator")
    result = dict(**{key: r[key] for key in SOURCE_FIELDS}, status="ok", downloaded=True,
        cadence_hours=CADENCE_HOURS, decoder=SOURCE_DECODER, source_replay_ok=True,
        legacy_sparse_replayed=len(sparse), legacy_sparse_expected=len(sparse), legacy_hourly_replayed=True,
        **three_hour_summaries(h, values, r["LONGITUDE"], r["LATITUDE"], days))
    result.update({"legacy_hourly_" + key: value for key, value in original.items()})
    return result


def failed_source(r, days, sparse_expected, error, downloaded=False):
    h = hours(SOURCE_YEAR)
    return dict(**{key: r[key] for key in SOURCE_FIELDS}, status="failed", downloaded=bool(downloaded), error=repr(error),
        cadence_hours=CADENCE_HOURS, decoder=SOURCE_DECODER, source_replay_ok=False,
        legacy_sparse_replayed=0, legacy_sparse_expected=int(sparse_expected), legacy_hourly_replayed=False,
        **three_hour_summaries(h, np.full(len(h), np.nan), r["LONGITUDE"], r["LATITUDE"], days))


def source_worker(r, sparse, legacy, days, out):
    provenance = dict(STATION=r["STATION"], year=SOURCE_YEAR, decoder=SOURCE_DECODER,
        status="failed", downloaded=False, decoded_archived=False, legacy_raw_byte_identity_available=False)
    try:
        raw, archived = freeze_download(gv.BASE + "/" + r["source_key"],
            out / "raw" / f"{r['STATION']}_{SOURCE_YEAR}.csv.gz")
        provenance.update(archived, downloaded=True)
        decoded, counts = parse_legacy_bytes(raw, r["source_key"], r["zone"])
        hourly = legacy_hourly_frame(r, decoded, days)
        decoded_path = out / "decoded" / f"{r['STATION']}_{SOURCE_YEAR}.csv.gz"
        write_csv(hourly, decoded_path)
        provenance.update(decoded_archived=True, decoded_sha256=file_sha256(decoded_path), **counts)
        # Keep decoded evidence even if either historical replay rejects it.
        result = source_station_reference(r, hourly, sparse, legacy, days)
        provenance.update(status="ok", source_replay_ok=True, legacy_sparse_replayed=len(sparse), legacy_hourly_replayed=True)
        return result, provenance
    except Exception as error:
        provenance.update(error=repr(error), source_replay_ok=False)
        return failed_source(r, days, len(sparse), error, provenance["downloaded"]), provenance


def acquire(source, frozen, shard, out, workers=6):
    if type(shard) is not int or shard not in range(SHARDS):
        raise ValueError("source shard")
    p, plan, sparse, legacy, manifest = read_source_inputs(source, frozen)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest["shard"] = shard
    manifest["code_sha256"] = {"reference": file_sha256(__file__), "legacy_decoder": file_sha256(gv.__file__)}
    validate_source_manifest(manifest, shard)
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    days = pd.DatetimeIndex(pd.to_datetime(p["schedule"], utc=True)).normalize().unique()
    by_sparse = {sid: rows for sid, rows in sparse.groupby("STATION")}
    by_legacy = legacy.set_index("STATION")
    selected = plan.sort_values("STATION").iloc[shard::SHARDS]
    rows, provenance = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(source_worker, r, by_sparse[r["STATION"]], by_legacy.loc[r["STATION"]], days, out)
                   for r in selected.to_dict("records")]
        for future in concurrent.futures.as_completed(futures):
            row, pro = future.result()
            rows.append(row); provenance.append(pro)
            print(json.dumps({key: row[key] for key in ("STATION", "status", "legacy_sparse_replayed", "ref_ok", "ref_known", "ref_n", "sparse_known")}), flush=True)
    result = pd.DataFrame(rows).sort_values("STATION")
    if len(result) != len(selected) or result.STATION.duplicated().any() or set(result.STATION) != set(selected.STATION):
        raise ValueError("source acquisition denominator")
    report = dict(status=SOURCE_STATUS, year=SOURCE_YEAR, shard=shard, planned=len(result),
        downloaded=int(result.downloaded.eq(True).sum()), replayed=int(result.source_replay_ok.eq(True).sum()),
        legacy_sparse_replayed=int(result.legacy_sparse_replayed.sum()),
        dense=int(result.ref_ok.eq(True).sum()), sparse_known30=int(result.sparse_known.ge(30).sum()),
        cadence_hours=CADENCE_HOURS, decoder=SOURCE_DECODER, no_fitting=True)
    write_csv(result, out / "reference_sites.csv.gz")
    write_csv(result[[key for key in SOURCE_FIELDS + ["status", "downloaded", "source_replay_ok", "error"] if key in result]], out / "ledger.csv")
    (out / "provenance.json").write_text(json.dumps(sorted(provenance, key=lambda row: row["STATION"]), indent=2))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    manifest["outputs"] = {name: file_sha256(out / name) for name in ("reference_sites.csv.gz", "summary.json", "provenance.json", "ledger.csv")}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def target_station_reference(r, hourly):
    h = hours(TARGET_YEAR)
    if (not pd.DatetimeIndex(hourly.slot).equals(h) or not hourly.STATION.eq(r["STATION"]).all() or
            not hourly.GHCN_ID.eq(r["GHCN_ID"]).all()):
        raise ValueError("target decoded annual identity")
    values = hourly.fog.to_numpy(float)
    if not np.isin(values[~np.isnan(values)], [0., 1.]).all():
        raise ValueError("nonbinary decoded target label")
    days = schedule(TARGET_YEAR).normalize().unique()
    night = np.asarray(solar_elevation(h, r["LONGITUDE"], r["LATITUDE"]) <= -5)
    original_masks = dict(night=night, reference=night & ~h.normalize().isin(days),
                          sampled=night & h.isin(schedule(TARGET_YEAR)))
    for name, mask in original_masks.items():
        if not hourly[name].isin([True, False]).all() or not np.array_equal(hourly[name].to_numpy(), mask):
            raise ValueError("target original mask replay: " + name)
    original = ref_summary(h, values, r["LONGITUDE"], r["LATITUDE"], days)
    compare_summary(original, r)
    original_sample = mask_summary(h, values, original_masks["sampled"], "sample")
    for key in ("sample_n", "sample_known", "sample_fog"):
        if original_sample[key] != r[key]:
            raise ValueError("target original sample replay: " + key)
    result = dict(**{key: r[key] for key in META_FIELDS}, year=TARGET_YEAR,
        status=r["status"], downloaded=bool(r["downloaded"]), cadence_hours=CADENCE_HOURS,
        decoder=TARGET_DECODER, legacy_hourly_replayed=True, legacy_sample_replayed=True,
        **three_hour_summaries(h, values, r["LONGITUDE"], r["LATITUDE"], days))
    result.update({"sample_" + key[7:]: value for key, value in result.copy().items() if key.startswith("sparse_")})
    result.update({"legacy_hourly_" + key: value for key, value in original.items()})
    result.update({"legacy_" + key: value for key, value in original_sample.items()})
    return result


def target_support_report(reference, plan, original_report):
    if original_report.get("gate") is not False:
        raise ValueError("original V0.37 hourly gate must remain false")
    report = support_report(reference, plan)
    report.update(status=TARGET_STATUS, cadence_hours=CADENCE_HOURS, decoder=TARGET_DECODER,
        original_hourly_gate=False, target_labels_previously_seen=True, retrospective=True,
        label_design=LABEL_DESIGN, original_hourly_report=original_report,
        warning="Specified after V0.37 target labels and cadence diagnostics were opened. Three-hour report-frequency estimand; original hourly support gate stays false. 2019 legacy ISD and 2025 documented GHCNh decoder policies differ. Previously exposed geography; no independent geographic validation. No target fitting or event-model inference here. Bounds concern unknown report labels, not physical fog.")
    return report


def target(root, refs, shards, out):
    root, refs, shards, out = map(pathlib.Path, (root, refs, shards, out))
    p, plan = read_plan(root)
    _, _, parent_inputs = metadata_inputs(root)
    paths = dict(target_plan=root / "plan.json", target_reference=refs / "reference_sites.csv.gz",
                 target_summary=refs / "summary.json", target_reference_manifest=refs / "input_manifest.json")
    raw = {key: verified_file(path, TARGET_INPUT_SHA256[key], key) for key, path in paths.items()}
    old = read_csv(paths["target_reference"])
    original_report = json.loads(raw["target_summary"])
    parent_manifest = json.loads(raw["target_reference_manifest"])
    if any(parent_manifest[key] != value for key, value in parent_inputs.items()) or parent_manifest.get("gates") != GATES:
        raise ValueError("target parent input manifest")
    if len(plan) != 501 or len(old) != 501 or support_report(old, plan) != original_report or original_report["gate"] is not False:
        raise ValueError("original target reference replay")
    shard_paths = []
    for path in sorted(shards.rglob("input_manifest.json")):
        value = json.loads(path.read_text())
        if "shard" in value and value.get("year") == TARGET_YEAR:
            shard_paths.append((path.parent, value))
    if len(shard_paths) != SHARDS or sorted(value.get("shard") for _, value in shard_paths) != list(range(SHARDS)):
        raise ValueError("four original target decoded shards required")
    decoded_paths, shard_inputs = {}, {}
    for folder, value in shard_paths:
        if (any(value[key] != expected for key, expected in parent_inputs.items()) or
                value.get("gates") != GATES or value.get("shards") != SHARDS):
            raise ValueError("target decoded shard provenance")
        sid = value["shard"]
        frame = read_csv(folder / "reference_sites.csv.gz")
        expected = set(plan.sort_values("STATION").iloc[sid::SHARDS].STATION)
        if frame.STATION.duplicated().any() or set(frame.STATION) != expected:
            raise ValueError("target decoded shard station denominator")
        shard_inputs[str(sid)] = {name: file_sha256(folder / name) for name in ("input_manifest.json", "reference_sites.csv.gz", "provenance.json")}
        for station in expected:
            decoded_paths[station] = folder / "decoded" / f"{station}_{TARGET_YEAR}.csv.gz"
    if set(decoded_paths) != set(plan.STATION):
        raise ValueError("target decoded station denominator")
    inventory = {station: file_sha256(path) for station, path in sorted(decoded_paths.items())}
    if inventory_digest(inventory) != TARGET_INPUT_SHA256["target_decoded_inventory"]:
        raise ValueError("frozen target decoded inventory mismatch")
    manifest = dict(status=TARGET_STATUS, year=TARGET_YEAR, cadence_hours=CADENCE_HOURS,
        decoder=TARGET_DECODER, label_design=LABEL_DESIGN, inputs=dict(TARGET_INPUT_SHA256),
        original_hourly_gate=False, target_labels_previously_seen=True,
        decoded_sha256=inventory, shard_input_sha256=shard_inputs, parent_inputs=parent_inputs,
        code_sha256=file_sha256(__file__))
    validate_target_manifest(manifest)
    rows = []
    for r in old.to_dict("records"):
        hourly = read_csv(decoded_paths[r["STATION"]], usecols=["slot", "STATION", "GHCN_ID", "fog", "night", "reference", "sampled"])
        rows.append(target_station_reference(r, hourly))
    result = pd.DataFrame(rows).sort_values("STATION")
    report = target_support_report(result, plan, original_report)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(result, out / "reference_sites.csv.gz")
    write_csv(query_frame(p), out / "queries.csv.gz")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    manifest["outputs"] = {name: file_sha256(out / name) for name in ("reference_sites.csv.gz", "queries.csv.gz", "summary.json")}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="mode", required=True)
    child = subparsers.add_parser("acquire")
    for key in ("source", "frozen", "out"):
        child.add_argument("--" + key, required=True)
    child.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    child.add_argument("--workers", type=int, default=6)
    child = subparsers.add_parser("target")
    for key in ("root", "refs", "shards", "out"):
        child.add_argument("--" + key, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    globals()[mode](**args)
