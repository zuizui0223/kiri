"""V0.39: documented GHCNh decoding of the unchanged 2019 source frame.

All 520 original sites stay in the ledger. Exactly 292 metadata-locked sites
have an unambiguous matching 2019 GHCNh file and can be requested. Retrieval is
measured against that disclosed 292-site request denominator, not all 520.
The 48 additional high sites are metadata-only candidates for a later study.

The source and already-inspected target use the same V0.35 documented decoder.
Both source outcomes use UTC hours divisible by three and solar elevation <=-5:
the sparse outcome is ON the 48 sampled dates and the reference is OFF them.
No models, target labels, event predictions, or outcome-dependent selection are
used here. Legacy and successor label agreement is a diagnostic, never a gate.
"""
import argparse
import concurrent.futures
import gzip
import io
import json
import os
import pathlib
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from scripts.fresh_global_calendar import blocks, outside, zones
from scripts.physics_ml_ghcnh_documented_bridge import freeze_download, parse_successor
from scripts.physics_ml_ghcnh_documented_codes import (
    documented_candidate, prepare_documented_fields, quality_accepted,
    INVALID_TOKEN, EXCLUDED_99,
)
from scripts.physics_ml_ghcnh_migration_audit import BASE, VARS
from scripts.physics_ml_ghcnh_mountain_plan import (
    canonical_history, canonical_metadata, geographic_matches, forbidden_aliases,
)
from scripts.physics_ml_ghcnh_report_bridge import WX, ROUTINE, EXPECTED_SOURCE, source_kind
from scripts.physics_ml_ghcnh_tagged_bridge import fast_collapse
from scripts.physics_ml_ghcnh_temporal_reference import aliases_for_year
from scripts.physics_ml_three_hour_reference import (
    CADENCE_HOURS, LABEL_DESIGN, digest, file_sha256, hours, inventory_digest,
    masks, read_csv, schedule, three_hour_summaries, verified_file, write_csv,
    validate_source_manifest as validate_legacy_shard_manifest,
    verify_outputs as verify_legacy_outputs,
)
from kiri.satellite_metrics import solar_elevation

YEAR = 2019
SHARDS = 4
PLANNED = 520
REQUESTED = 292
DECODER = "ghcnh_documented_v035"
PLAN_STATUS = "locked_2019_documented_ghcnh_source_plan"
ACQUIRE_STATUS = "documented_2019_source_acquisition"
REFERENCE_STATUS = "documented_2019_source_reference_support"
FUTURE_RANK_SEED = "kiri-ml-v039-2019-high-source:"
FUTURE_CAP = 24
GEO = ["LONGITUDE", "LATITUDE", "ELEVATION"]
META_FIELDS = ["STATION", "GHCN_ID", "year", "block", "zone", "band"] + GEO
ENDPOINT_FIELDS = ("n", "known", "fog", "rate", "coverage", "months", "ok", "lower", "upper")
MAPPING_REASONS = {"requested": 292, "no_geometry_match": 217,
    "ambiguous_geometry_match": 1, "nonunique_reverse_match": 4, "missing_2019_file": 6}
GATES = dict(planned_sites=520, prelocked_requested_sites=292, retrieval_fraction=.8,
    reference_known_fraction=.7, months_at_half_known=10,
    retrieval_denominator="prelocked metadata-requested sites", label_agreement_gate=False)
# The deterministic plan contains no self hash or code hash.
PLAN_SHA256 = "97163fd679ce191ea71d0935d5232fee27ffa6bf553e1ec0cfa4d7e371a15563"
LEGACY_INPUT_SHA256 = {
    "source_reference.csv.gz": "84339182907ed9d7e57577c12bbfe8ea111c494c4c02daf402f800bfd0f94d9f",
    "summary.json": "ca2989da849038d1979effe7f11834ca12ee1c281a6e4ea192b5d5ba172dd288",
    "input_manifest.json": "86243674cb38f19041d164bd5f12f792db229fc1579aad77b367f85ed23429e6",
}
SNAPSHOT_INPUT_SHA256 = {
    "v037/frozen_plan/metadata/legacy_history.csv": "1994747ab4af1b97e63adb434b4d0d022f2daee76f0c144ea9ab46be2d906604",
    "v037/frozen_plan/metadata/station_list.csv": "812ea50bd5efd1b9cc09d5800c55825b3d43b3c5aa75ab17b2848f43b1bfaaef",
    "v037/frozen_plan/plan.json": "a056aaf9780a76b862208876782b8a8aa675ecaf761f003311b48235d631d09e",
    "v038/source_inputs/plan/2019/plan.json": "70afd5a682b06a6f3acec255f2dc440f14c4e448da0d7b774b2d903e8efe940a",
    "v039/metadata/inventory_2019/inventory.json": "0d50696e475e6fec49b3d5ac5a95b6a4838be0719d1206ded82dd9584f50b70f",
    "v039/metadata/base520_crosswalk_2019.csv": "258699ad2154f79fd70daf1453b99549dab1e9745ccadc41dd39bd0124c03d82",
    "v039/metadata/history_crosswalk_2019.csv": "f48ee142e6fd4a64e409a5437edfcf4bc6a7caffd38cbf2a78cfb2b2d3273c70",
    "v039/metadata/high_addition_candidates_2019.csv": "c52f04169562c1dff51f41279b11b460823eb7f8dfcc64816109e91a1e1678d9",
    "v039/metadata/high_addition_one_per_block_2019.csv": "703f30fb27f1bbeba141b8b944ac34dce4094432620c1a1a02cd9a24b15aa40a",
}
SNAPSHOT_INPUT_SHA256.update({"v038/frozen/" + key: value for key, value in LEGACY_INPUT_SHA256.items()})
LEGACY_ARTIFACTS = {
    "run_id": 49258079147,
    "frozen_id": 16737326182,
    "shards": {
        "0": {"id": 16736349792, "name": "three-hour-source-v038-0"},
        "1": {"id": 16737007869, "name": "three-hour-source-v038-1"},
        "2": {"id": 16735349929, "name": "three-hour-source-v038-2"},
        "3": {"id": 16737401585, "name": "three-hour-source-v038-3"},
    },
}


def read_legacy_inputs(frozen):
    frozen = pathlib.Path(frozen)
    raw = {name: verified_file(frozen / name, expected, "V038 " + name)
           for name, expected in LEGACY_INPUT_SHA256.items()}
    d = read_csv(frozen / "source_reference.csv.gz")
    summary, manifest = json.loads(raw["summary.json"]), json.loads(raw["input_manifest.json"])
    if (len(d) != PLANNED or d.STATION.duplicated().any() or not d.year.eq(YEAR).all() or
            not d.status.eq("ok").all() or not d.source_replay_ok.eq(True).all() or
            not d.decoder.eq("legacy_isd_v027").all() or not d.cadence_hours.eq(3).all() or
            summary.get("status") != "three_hour_2019_source_calibration" or
            summary.get("planned") != 520 or summary.get("eligible") != 157 or
            summary.get("gate") is not True or manifest.get("label_design") != LABEL_DESIGN):
        raise ValueError("frozen V0.38 source identity")
    if set(manifest.get("source_shards", {})) != {str(i) for i in range(SHARDS)}:
        raise ValueError("four frozen V0.38 source shards")
    return d, summary, manifest


def checked_inventory(snapshot):
    path = pathlib.Path(snapshot) / "v039/metadata/inventory_2019/inventory.json"
    inventory = json.loads(path.read_text())
    if (inventory.get("year") != YEAR or inventory.get("prefix") != "hourly/access/by-year/2019/psv/" or
            inventory.get("observations_requested") is not False or len(inventory.get("pages", [])) != 19):
        raise ValueError("2019 metadata-only inventory identity")
    entries, total = {}, 0
    for page in inventory["pages"]:
        name = page["file"]
        if not re.fullmatch(r"page_\d{3}\.xml", name):
            raise ValueError("inventory page path")
        raw = verified_file(path.parent / name, page["sha256"], name)
        if len(raw) != page["bytes"]:
            raise ValueError("inventory page size")
        root = ET.fromstring(raw)
        for record in root.findall("{*}Contents"):
            total += 1
            key = record.findtext("{*}Key") or ""
            match = re.fullmatch(r"hourly/access/by-year/2019/psv/GHCNh_([A-Za-z0-9]{11})_2019\.psv", key)
            if not match:
                continue
            if match[1] in entries:
                raise ValueError("duplicate inventory station")
            entries[match[1]] = dict(key=key, size=int(record.findtext("{*}Size") or 0),
                etag=record.findtext("{*}ETag"), last_modified=record.findtext("{*}LastModified"))
    if entries != inventory["entries"] or len(entries) != 17667 or total != 18101:
        raise ValueError("inventory XML replay")
    return inventory, total


def history_for_2019(raw):
    all_history, _, _ = canonical_history(raw)
    h = all_history[all_history.BEGIN.le(20191231) & all_history.END.ge(20190101) &
                    all_history["ELEV(M)"].between(-100, 5000)].copy()
    fields = ["LAT", "LON", "ELEV(M)", "ICAO"]
    ambiguous = set(h.groupby("id")[fields].nunique(dropna=False).gt(1).any(axis=1).loc[lambda s: s].index)
    h = h[~h.id.isin(ambiguous)].drop_duplicates(["id"] + fields).drop_duplicates("id")
    return all_history, h, ambiguous


def mapping_columns(frame, metadata):
    q = frame.copy()
    matches = geographic_matches(q, metadata)
    q["metadata_matches"] = [len(x) for x in matches]
    q["GHCN_ID"] = [x[0] if len(x) == 1 else "" for x in matches]
    q["matching_GHCN_IDs"] = [";".join(x) for x in matches]
    return q


def mapping_reason(row):
    if row["metadata_matches"] == 0:
        return "no_geometry_match"
    if row["metadata_matches"] != 1:
        return "ambiguous_geometry_match"
    if row["nonunique_reverse_match"]:
        return "nonunique_reverse_match"
    if not row["year_file_present"]:
        return "missing_2019_file"
    return "requested"


def build_plan(snapshot):
    """Rebuild solely from committed metadata; no network access is possible."""
    snapshot = pathlib.Path(snapshot)
    for name, expected in SNAPSHOT_INPUT_SHA256.items():
        verified_file(snapshot / name, expected, name)
    inventory, listing_total = checked_inventory(snapshot)
    entries = inventory["entries"]
    raw_history = pd.read_csv(snapshot / "v037/frozen_plan/metadata/legacy_history.csv", dtype=str, keep_default_na=False)
    raw_meta = pd.read_csv(snapshot / "v037/frozen_plan/metadata/station_list.csv", dtype=str, keep_default_na=False)
    all_history, h, ambiguous_history = history_for_2019(raw_history)
    meta, ambiguous_meta = canonical_metadata(raw_meta)
    h = mapping_columns(h, meta)
    unique = h[h.metadata_matches.eq(1)]
    reverse = set(unique.loc[unique.GHCN_ID.duplicated(keep=False), "GHCN_ID"])
    h["nonunique_reverse_match"] = h.GHCN_ID.isin(reverse)
    h["year_file_present"] = h.GHCN_ID.isin(entries)
    h["block"], h["zone"] = blocks(h.LON, h.LAT), zones(h.LON, h.LAT)
    original = json.loads((snapshot / "v038/source_inputs/plan/2019/plan.json").read_text())
    target = json.loads((snapshot / "v037/frozen_plan/plan.json").read_text())
    base, target_sites = pd.DataFrame(original["sites"]), pd.DataFrame(target["sites"])
    base["id"], target_sites["id"] = base.id.astype(str), target_sites.id.astype(str)
    if original["year"] != YEAR or len(base) != 520 or len(target_sites) != 501:
        raise ValueError("base/target metadata denominator")
    if not pd.DatetimeIndex(pd.to_datetime(original["schedule"], utc=True)).equals(schedule(YEAR)):
        raise ValueError("unchanged source predictor calendar")
    base = mapping_columns(base, meta)
    base["nonunique_reverse_match"] = base.GHCN_ID.isin(reverse)
    base["year_file_present"] = base.GHCN_ID.isin(entries)
    base_ids, base_blocks = set(base.id), set(base.block)
    target_ids, target_blocks, target_gids = set(target_sites.id), set(target_sites.block), set(target_sites.GHCN_ID)
    records = []
    for row in base.sort_values("id").to_dict("records"):
        reason = mapping_reason(row)
        request = reason == "requested"
        geometry = dict(STATION=row["id"], GHCN_ID=row["GHCN_ID"],
            LONGITUDE=row["LON"], LATITUDE=row["LAT"], ELEVATION=row["ELEV(M)"])
        aliases = aliases_for_year(geometry, raw_meta, all_history, YEAR) if request else {}
        records.append(dict(id=row["id"], GHCN_ID=row["GHCN_ID"], LON=float(row["LON"]), LAT=float(row["LAT"]),
            **{"ELEV(M)": float(row["ELEV(M)"])}, block=row["block"], zone=row["zone"],
            band=2 if row["ELEV(M)"] >= 1500 else 1 if row["ELEV(M)"] >= 500 else 0,
            request=request, mapping_reason=reason, metadata_matches=int(row["metadata_matches"]),
            matching_GHCN_IDs=row["matching_GHCN_IDs"].split(";") if row["matching_GHCN_IDs"] else [],
            nonunique_reverse_match=bool(row["nonunique_reverse_match"]),
            year_file_present=bool(row["year_file_present"]), aliases_2019=aliases,
            source_key=entries[row["GHCN_ID"]]["key"] if request else "",
            legacy_source_key=row["source_key"], target_id_overlap=row["id"] in target_ids,
            target_block_overlap=row["block"] in target_blocks, target_ghcn_overlap=row["GHCN_ID"] in target_gids))
    reasons = pd.Series([r["mapping_reason"] for r in records]).value_counts().to_dict()
    if reasons != MAPPING_REASONS:
        raise ValueError("metadata-locked 292/520 request population")
    legacy, _, legacy_manifest = read_legacy_inputs(snapshot / "v038/frozen")
    sites = pd.DataFrame(records).rename(columns={"id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    paired = sites.merge(legacy, on="STATION", validate="one_to_one", suffixes=("", "_legacy"))
    for key in GEO + ["zone", "block", "band"]:
        same = (np.allclose(paired[key], paired[key + "_legacy"], rtol=0, atol=1e-10)
                if key in GEO else paired[key].eq(paired[key + "_legacy"]).all())
        if not same:
            raise ValueError("unchanged frozen 2019 geometry: " + key)
    # Freeze the future high-candidate list without permitting its acquisition.
    high = h[h.metadata_matches.eq(1) & ~h.nonunique_reverse_match & h.year_file_present &
             h["ELEV(M)"].ge(1500) & ~h.id.isin(base_ids | target_ids) &
             ~h.block.isin(base_blocks | target_blocks) & outside(h.LON, h.LAT)].copy()
    forbidden = forbidden_aliases(all_history, meta, base_ids | target_ids) | target_gids | set(base.loc[base.metadata_matches.eq(1), "GHCN_ID"])
    high = high[~high.GHCN_ID.isin(forbidden)].copy()
    high["rank"] = high.id.map(lambda sid: digest((FUTURE_RANK_SEED + sid).encode()))
    selected = high.sort_values(["rank", "id"]).drop_duplicates("block").groupby("zone", sort=True).head(FUTURE_CAP)
    future_path = snapshot / "v039/metadata/high_addition_one_per_block_2019.csv"
    future = pd.read_csv(future_path, dtype={"id": str, "GHCN_ID": str, "block": str, "zone": str})
    if len(high) != 65 or len(selected) != 48 or selected.zone.nunique() != 6 or future.id.tolist() != selected.id.tolist():
        raise ValueError("future metadata-only high selection replay")
    matched = future.merge(selected, on="id", validate="one_to_one", suffixes=("", "_new"))
    for key in ["GHCN_ID", "block", "zone", "rank", "LAT", "LON", "ELEV(M)"]:
        same = (np.allclose(matched[key], matched[key + "_new"], rtol=0, atol=1e-12)
                if key in ["LAT", "LON", "ELEV(M)"] else matched[key].eq(matched[key + "_new"]).all())
        if not same:
            raise ValueError("future candidate metadata replay: " + key)
    if any(future.source_key != future.GHCN_ID.map(lambda gid: entries[gid]["key"])):
        raise ValueError("future candidate source key")
    result = dict(status=PLAN_STATUS, version="V0.39", study="source_decoder_harmonization_only", year=YEAR,
        planned=PLANNED, requested=REQUESTED, metadata_ineligible=PLANNED - REQUESTED,
        decoder=DECODER, cadence_hours=CADENCE_HOURS, label_design=LABEL_DESIGN,
        schedule=original["schedule"], gates=GATES, mapping_reason_counts=MAPPING_REASONS,
        mapping_policy=dict(history_overlap_begin_max=20191231, history_overlap_end_min=20190101,
            latitude_tolerance_degrees=.001, longitude_tolerance_degrees=.001, elevation_tolerance_m=10.,
            ghcn_identifier_pattern="[A-Za-z0-9]{11}", one_to_one_against_all_2019_history=True,
            observation_geometry="unchanged original 2019 source coordinates",
            aliases="V0.37 aliases_for_year with year=2019; exact ISD343 identity also supported"),
        inventory=dict(standard_identifier_files=len(entries), listing_entries=listing_total,
            ignored_other_identifier_files=listing_total - len(entries), pages=len(inventory["pages"]),
            presence_is_not_coverage=True),
        structural_metadata=dict(history_year_overlap=len(h), ambiguous_history_ids=len(ambiguous_history),
            ambiguous_metadata_ids=len(ambiguous_meta)),
        source_target_overlap=dict(ids=int(sites.target_id_overlap.sum()), blocks=int(sites.target_block_overlap.sum()),
            ghcn_ids=int(sites.target_ghcn_overlap.sum())),
        input_sha256=dict(SNAPSHOT_INPUT_SHA256), legacy_artifacts=LEGACY_ARTIFACTS,
        legacy_shard_hashes=legacy_manifest["source_shards"], sites=records,
        future_high_candidates=dict(acquire_in_v039=False, candidates=65, selected=48, zones=6,
            rank_seed=FUTURE_RANK_SEED, per_zone_cap=FUTURE_CAP, one_per_2degree_block=True,
            exclusions="all base and 2025 target station IDs, 2-degree blocks and potential GHCN aliases; outside original region",
            csv_sha256=file_sha256(future_path), selected_ids=selected.id.tolist(),
            zone_counts={key: int(value) for key, value in selected.groupby("zone").size().items()}),
        paired_slot_diagnostic=dict(required=True, scopes=["sparse3h", "reference3h"],
            include_known_unknown_and_binary_disagreement=True, label_agreement_gate=False),
        warning="Target2025 labels and V0.38 predictions were seen before V0.39. This is retrospective temporal transfer in previously exposed geography. The 228 structural metadata exclusions remain in the 520-site ledger. The 80% retrieval gate uses only the prelocked 292 requestable sites. No source-feature changes, model fitting, or new high-site observations are authorized by this source reference plan.")
    return result, future_path.read_bytes()


def plan(snapshot, out, high_out=None):
    result, future_raw = build_plan(snapshot)
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if high_out:
        high_path = pathlib.Path(high_out)
        high_path.parent.mkdir(parents=True, exist_ok=True)
        high_path.write_bytes(future_raw)
    print(json.dumps(dict(status=PLAN_STATUS, planned=520, requested=292,
        metadata_ineligible=228, plan_sha256=file_sha256(path), future_csv_sha256=digest(future_raw))), flush=True)
    return result


def read_plan(path):
    p = json.loads(verified_file(path, PLAN_SHA256, "V039 source plan"))
    if (p.get("status") != PLAN_STATUS or p.get("year") != YEAR or p.get("planned") != PLANNED or
            p.get("requested") != REQUESTED or p.get("decoder") != DECODER or
            p.get("label_design") != LABEL_DESIGN or p.get("gates") != GATES or
            p.get("input_sha256") != SNAPSHOT_INPUT_SHA256 or p.get("mapping_reason_counts") != MAPPING_REASONS or
            p.get("future_high_candidates", {}).get("acquire_in_v039") is not False):
        raise ValueError("locked source plan declaration")
    if not pd.DatetimeIndex(pd.to_datetime(p["schedule"], utc=True)).equals(schedule(YEAR)):
        raise ValueError("source plan calendar")
    sites = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE", "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    sites["STATION"] = sites.STATION.astype(str)
    sites["year"] = YEAR
    if len(sites) != PLANNED or any(sites[key].duplicated().any() for key in ("STATION", "block")):
        raise ValueError("all 520 source identities required")
    if (not sites.request.map(lambda x: type(x) is bool).all() or int(sites.request.sum()) != REQUESTED or
            sites.loc[sites.request, "GHCN_ID"].duplicated().any() or
            not sites.request.eq(sites.mapping_reason.eq("requested")).all() or
            sites.mapping_reason.value_counts().to_dict() != MAPPING_REASONS):
        raise ValueError("prelocked source request denominator")
    if (not sites.STATION.str.fullmatch(r"\d{11}").all() or not np.isfinite(sites[GEO].to_numpy(float)).all() or
            not pd.Series(blocks(sites.LONGITUDE, sites.LATITUDE), index=sites.index).eq(sites.block).all() or
            not pd.Series(zones(sites.LONGITUDE, sites.LATITUDE), index=sites.index).eq(sites.zone).all()):
        raise ValueError("source plan identity/geometry")
    band = np.select([sites.ELEVATION.ge(1500), sites.ELEVATION.ge(500)], [2, 1], default=0)
    if not sites.band.eq(band).all():
        raise ValueError("source plan elevation band")
    for row in sites.to_dict("records"):
        expected_key = f"hourly/access/by-year/{YEAR}/psv/GHCNh_{row['GHCN_ID']}_{YEAR}.psv" if row["request"] else ""
        if row["source_key"] != expected_key or (row["request"] and not re.fullmatch(r"[A-Za-z0-9]{11}", row["GHCN_ID"])):
            raise ValueError("source station-year request key")
        if not isinstance(row["aliases_2019"], dict) or any(value not in ("WMO", "ICAO") for value in row["aliases_2019"].values()):
            raise ValueError("source plan alias policy")
    return p, sites


def boolean_column(values, name):
    if not values.map(lambda value: isinstance(value, (bool, np.bool_))).all():
        raise ValueError("nonboolean " + name)


def validate_plan_geometry(sites, legacy):
    if len(legacy) != len(sites) or set(legacy.STATION) != set(sites.STATION):
        raise ValueError("legacy/source station denominator")
    z = sites.merge(legacy, on="STATION", validate="one_to_one", suffixes=("", "_old"))
    for key in GEO + ["year", "zone", "block", "band"]:
        equal = (np.allclose(z[key], z[key + "_old"], rtol=0, atol=1e-10)
                 if key in GEO else z[key].eq(z[key + "_old"]).all())
        if not equal:
            raise ValueError("original 2019 source geometry: " + key)


def read_legacy_hourly(path, expected_hash, row):
    raw = verified_file(path, expected_hash, "legacy decoded " + row["STATION"])
    d = pd.read_csv(io.BytesIO(raw), compression="gzip", dtype={"STATION": str},
        usecols=["STATION", "slot", "fog", "night", "sparse3h", "reference3h"])
    d["slot"] = pd.to_datetime(d.slot, utc=True, errors="raise")
    h = hours(YEAR)
    if not pd.DatetimeIndex(d.slot).equals(h) or not d.STATION.eq(row["STATION"]).all():
        raise ValueError("legacy decoded annual identity")
    values = d.fog.to_numpy(float)
    if not np.isin(values[~np.isnan(values)], [0., 1.]).all():
        raise ValueError("nonbinary legacy decoded label")
    days = schedule(YEAR).normalize().unique()
    sparse, reference = masks(h, row["LONGITUDE"], row["LATITUDE"], days)
    expected_masks = dict(night=solar_elevation(h, row["LONGITUDE"], row["LATITUDE"]) <= -5,
                          sparse3h=sparse, reference3h=reference)
    for key, expected in expected_masks.items():
        boolean_column(d[key], "legacy " + key)
        if not np.array_equal(d[key].to_numpy(), expected):
            raise ValueError("legacy decoded mask replay: " + key)
    summary = three_hour_summaries(h, values, row["LONGITUDE"], row["LATITUDE"], days)
    for key, expected in summary.items():
        equal = (row[key] == expected if key.endswith("_ok") else
                 np.isclose(row[key], expected, rtol=0, atol=1e-12, equal_nan=True))
        if not equal:
            raise ValueError("V038 decoded endpoint replay: " + key)
    return values


def legacy_shard_inputs(root, p, sites, legacy, shard):
    """Authenticate and replay all old hours before any successor request."""
    root = pathlib.Path(root)
    expected = p["legacy_shard_hashes"][str(shard)]
    names = {"input_manifest": "input_manifest.json", "reference_sites": "reference_sites.csv.gz", "summary": "summary.json"}
    for key, name in names.items():
        verified_file(root / name, expected[key], "legacy shard " + name)
    manifest = json.loads((root / "input_manifest.json").read_text())
    validate_legacy_shard_manifest(manifest, shard)
    verify_legacy_outputs(root, manifest)
    selected = sites.sort_values("STATION").iloc[shard::SHARDS]
    old = legacy.set_index("STATION", drop=False)
    reference = read_csv(root / "reference_sites.csv.gz")
    if reference.STATION.duplicated().any() or set(reference.STATION) != set(selected.STATION):
        raise ValueError("legacy shard station denominator")
    provenance = json.loads((root / "provenance.json").read_text())
    if len(provenance) != len(selected) or {r["STATION"] for r in provenance} != set(selected.STATION):
        raise ValueError("legacy raw/decoded provenance denominator")
    by = {r["STATION"]: r for r in provenance}
    values, decoded_hashes = {}, {}
    for row in selected.to_dict("records"):
        sid = row["STATION"]
        pro = by[sid]
        if (pro.get("year") != YEAR or pro.get("status") != "ok" or
                pro.get("decoder") != "legacy_isd_v027" or pro.get("source_replay_ok") is not True or
                pro.get("decoded_archived") is not True):
            raise ValueError("legacy source provenance: " + sid)
        values[sid] = read_legacy_hourly(root / "decoded" / f"{sid}_{YEAR}.csv.gz", pro["decoded_sha256"], old.loc[sid])
        decoded_hashes[sid] = pro["decoded_sha256"]
    return values, dict(shard=shard, manifest_sha256=expected["input_manifest"],
        provenance_sha256=file_sha256(root / "provenance.json"), decoded_sha256=decoded_hashes,
        decoded_inventory_sha256=inventory_digest(decoded_hashes), all_legacy_replayed=True)


STATES = ("negative", "positive", "unknown")
CELL_FIELDS = ["old_" + old + "_new_" + new for old in STATES for new in STATES]
PAIR_FIELDS = ["n", "old_known", "new_known", "old_fog", "new_fog", "both_known", "agree", "disagree"] + CELL_FIELDS


def paired_counts(old, new, mask):
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if old.shape != new.shape or mask.shape != old.shape:
        raise ValueError("paired diagnostic shape")
    for values in (old, new):
        if not np.isin(values[~np.isnan(values)], [0., 1.]).all():
            raise ValueError("nonbinary paired endpoint")
    a, b = old[mask], new[mask]
    old_known, new_known = np.isfinite(a), np.isfinite(b)
    joint = old_known & new_known
    out = dict(n=int(mask.sum()), old_known=int(old_known.sum()), new_known=int(new_known.sum()),
        old_fog=int(np.nansum(a)), new_fog=int(np.nansum(b)), both_known=int(joint.sum()),
        agree=int((joint & (a == b)).sum()), disagree=int((joint & (a != b)).sum()))
    old_states, new_states = [a == 0., a == 1., ~old_known], [b == 0., b == 1., ~new_known]
    for old_name, old_mask in zip(STATES, old_states):
        for new_name, new_mask in zip(STATES, new_states):
            out["old_" + old_name + "_new_" + new_name] = int((old_mask & new_mask).sum())
    return out


def paired_diagnostics(row, old_values, new_values):
    sparse, reference = masks(hours(YEAR), row["LONGITUDE"], row["LATITUDE"], schedule(YEAR).normalize().unique())
    out = {}
    for prefix, mask in (("sparse", sparse), ("ref", reference)):
        out.update({"paired_" + prefix + "_" + key: value for key, value in paired_counts(old_values, new_values, mask).items()})
    return out


SOURCE_COLUMNS = ["STATION", "field", "source", "quality", "rows", "family_supported", "qc_accepted"]
TOKEN_COLUMNS = ["STATION", "field", "raw_token", "adapted_token", "rows"]
REASON_COLUMNS = ["STATION", "scope", "month", "reason", "count"]


def record_diagnostics(d, r, aliases):
    """The V0.37 raw-record diagnostics with the explicitly requested year."""
    prepared = prepare_documented_fields(d)
    reasons = pd.Series("candidate_record", index=d.index, dtype=object)
    def mark(mask, label):
        reasons.loc[reasons.eq("candidate_record") & mask] = label
    xyz = d[GEO].apply(pd.to_numeric, errors="coerce")
    geom = ((xyz.LATITUDE - r["LATITUDE"]).abs().le(.001) &
        ((xyz.LONGITUDE - r["LONGITUDE"] + 180) % 360 - 180).abs().le(.001) &
        (xyz.ELEVATION - r["ELEVATION"]).abs().le(10))
    mark(~geom, "geometry_mismatch")
    mark(~d.visibility_Report_Type.isin(ROUTINE), "nonroutine_report")
    kind = d.visibility_Source_Station_ID.map(lambda value: source_kind(value, r["STATION"], aliases))
    mark(~d.visibility_Source_Code.isin(EXPECTED_SOURCE.values()), "unsupported_visibility_source")
    mark(kind.isna(), "unverified_visibility_station")
    mark(~d.visibility_Source_Code.eq(kind.map(EXPECTED_SOURCE)), "visibility_source_identity_conflict")
    slot = d.time.dt.round("h")
    offset = (d.time - slot).abs().dt.total_seconds() / 60
    mark(offset.gt(20) | slot.dt.year.ne(YEAR), "off_hour_lattice")
    mark(prepared.visibility_Quality_Code.ne("1"), "visibility_quality")
    vis = pd.to_numeric(d.visibility, errors="coerce") * 1000.
    mark(~vis.between(0, 160000), "visibility_value")
    for field in WX:
        present = prepared[field].ne("")
        same = (d[field + "_Source_Station_ID"].eq(d.visibility_Source_Station_ID) &
            d[field + "_Source_Code"].eq(d.visibility_Source_Code) &
            d[field + "_Report_Type"].eq(d.visibility_Report_Type))
        mark(present & ~same, "weather_provenance_conflict")
        mark(present & prepared[field + "_Quality_Code"].ne("1"), "weather_quality")
        mark(prepared[field].eq(INVALID_TOKEN), "undocumented_weather_token")
        mark(prepared[field].eq(EXCLUDED_99), "legacy_weather_code99")
    inventory, tokens = [], []
    for field in ["visibility"] + WX + [key for key in VARS if "_AU" in key and key in d]:
        if not {field + "_Source_Code", field + "_Quality_Code"} <= set(d):
            raise ValueError("source inventory schema: " + field)
        q = d.loc[d[field].ne(""), [field, field + "_Source_Code", field + "_Quality_Code"]]
        au = "_AU" in field
        for (source, qc), group in q.groupby([field + "_Source_Code", field + "_Quality_Code"], dropna=False):
            inventory.append(dict(STATION=r["STATION"], field=field, source=str(source), quality=str(qc),
                rows=len(group), family_supported=not au, qc_accepted=None if au else quality_accepted(source, qc)))
    for field in WX:
        q = pd.DataFrame({"raw_token": d[field], "adapted": prepared[field]})
        for (raw, adapted), group in q[q.raw_token.ne("")].groupby(["raw_token", "adapted"], dropna=False):
            tokens.append(dict(STATION=r["STATION"], field=field, raw_token=raw, adapted_token=adapted, rows=len(group)))
    return reasons, inventory, tokens


def hourly_flags(r):
    h = hours(YEAR)
    sparse, reference = masks(h, r["LONGITUDE"], r["LATITUDE"], schedule(YEAR).normalize().unique())
    return pd.DataFrame(dict(slot=h, STATION=r["STATION"], GHCN_ID=r["GHCN_ID"],
        night=np.asarray(solar_elevation(h, r["LONGITUDE"], r["LATITUDE"]) <= -5),
        sparse3h=sparse, reference3h=reference))


def endpoint_row(r, values, old_values, status, downloaded, acquisition_state):
    result = dict(**{key: r[key] for key in META_FIELDS}, request=bool(r["request"]),
        mapping_reason=r["mapping_reason"], cadence_hours=CADENCE_HOURS, decoder=DECODER,
        status=status, downloaded=bool(downloaded), acquisition_state=acquisition_state,
        source_replay_ok=status == "ok", legacy_replay_ok=True, error="",
        **three_hour_summaries(hours(YEAR), values, r["LONGITUDE"], r["LATITUDE"], schedule(YEAR).normalize().unique()))
    result.update(paired_diagnostics(r, old_values, values))
    return result


def station_reference(r, d, old_values):
    aliases = r["aliases_2019"]
    candidate = documented_candidate(d, r, aliases, year=YEAR)
    reasons, sources, tokens = record_diagnostics(d, r, aliases)
    candidate["unknown_reason"] = reasons.loc[candidate.index]
    candidate.loc[candidate.fog_candidate.notna(), "unknown_reason"] = "known"
    candidate.loc[candidate.fog_candidate.isna() & candidate.unknown_reason.eq("candidate_record"), "unknown_reason"] = "fog_definition_unknown"
    reasons.loc[candidate.index] = candidate.unknown_reason
    candidate = fast_collapse(candidate).sort_values(["offset", "time", "report_type"]).drop_duplicates("slot")
    candidate.loc[candidate.duplicate_conflict.eq(True), "unknown_reason"] = "duplicate_conflict"
    if candidate.slot.duplicated().any():
        raise ValueError("duplicate decoded nominal hour")
    h = hours(YEAR)
    hourly = candidate.set_index("slot").reindex(h)
    hourly.index.name = "slot"
    hourly["unknown_reason"] = hourly.unknown_reason.fillna("no_supported_routine_report")
    values = hourly.fog_candidate.to_numpy(float)
    result = endpoint_row(r, values, old_values, "ok", True, "ok")
    result.update(raw_records=len(d), decoded_hourly_records=len(candidate),
        raw_source999_visibility=int(d.visibility_Source_Code.eq("999").sum()),
        raw_au_present=int(d[[field for field in VARS if "_AU" in field and field in d]].ne("").any(axis=1).sum()))
    hourly = hourly.rename(columns={"fog_candidate": "fog"}).reset_index()
    for key, values0 in hourly_flags(r).items():
        hourly[key] = values0
    reason_rows = []
    for month in range(1, 13):
        for reason, count in reasons[d.time.dt.month.eq(month)].value_counts().items():
            reason_rows.append(dict(STATION=r["STATION"], scope="raw_records", month=month, reason=reason, count=int(count)))
        for scope in ("sparse3h", "reference3h"):
            q = hourly[hourly[scope] & hourly.slot.dt.month.eq(month)]
            for reason, count in q.unknown_reason.value_counts().items():
                reason_rows.append(dict(STATION=r["STATION"], scope=scope, month=month, reason=reason, count=int(count)))
    return result, hourly, sources, tokens, reason_rows


def failed_station(r, old_values, error=None, downloaded=False):
    state = ("not_requested_metadata" if not r["request"] else
             "decode_failed" if downloaded else "download_failed")
    reason = r["mapping_reason"] if not r["request"] else state
    hourly = hourly_flags(r)
    hourly["fog"] = np.nan
    hourly["unknown_reason"] = reason
    result = endpoint_row(r, hourly.fog.to_numpy(float), old_values, "failed", downloaded, state)
    result.update(error=repr(error) if error is not None else "", raw_records=0,
        decoded_hourly_records=0, raw_source999_visibility=0, raw_au_present=0)
    reason_rows = []
    for month in range(1, 13):
        for scope in ("sparse3h", "reference3h"):
            count = int((hourly[scope] & hourly.slot.dt.month.eq(month)).sum())
            if count:
                reason_rows.append(dict(STATION=r["STATION"], scope=scope, month=month, reason=reason, count=count))
    return result, hourly, [], [], reason_rows


def worker(r, old_values, old_hash, out):
    provenance = dict(STATION=r["STATION"], GHCN_ID=r["GHCN_ID"], year=YEAR, decoder=DECODER,
        request=bool(r["request"]), mapping_reason=r["mapping_reason"], aliases=r["aliases_2019"],
        status="failed", downloaded=False, legacy_replay_ok=True, legacy_decoded_sha256=old_hash)
    if not r["request"]:
        result = failed_station(r, old_values)
    else:
        try:
            raw, captured = freeze_download(BASE + "/" + r["source_key"],
                out / "raw" / f"GHCNh_{r['GHCN_ID']}_{YEAR}.psv.gz")
            provenance.update(captured, downloaded=True)
            provenance["raw_archive_sha256"] = file_sha256(out / "raw" / captured["archive"])
            decoded = parse_successor(raw, r["STATION"], r["GHCN_ID"], YEAR)
            result = station_reference(r, decoded, old_values)
            provenance["status"] = "ok"
        except Exception as error:
            provenance["error"] = repr(error)
            result = failed_station(r, old_values, error, provenance["downloaded"])
    row, hourly, sources, tokens, reasons = result
    path = out / "decoded" / f"{r['STATION']}_{YEAR}.csv.gz"
    write_csv(hourly, path)
    provenance.update(decoded_archive=path.name, decoded_sha256=file_sha256(path),
        acquisition_state=row["acquisition_state"], source_replay_ok=row["source_replay_ok"])
    return row, sources, tokens, reasons, provenance


def requested_ids_digest(p):
    return digest(json.dumps(sorted(row["id"] for row in p["sites"] if row["request"]), separators=(",", ":")).encode())


def base_manifest(p, shard=None):
    result = dict(status=ACQUIRE_STATUS if shard is not None else REFERENCE_STATUS,
        year=YEAR, cadence_hours=CADENCE_HOURS, decoder=DECODER, plan_sha256=PLAN_SHA256,
        planned=PLANNED, requested=REQUESTED, metadata_ineligible=PLANNED - REQUESTED,
        label_design=LABEL_DESIGN, gates=GATES, legacy_input_sha256=LEGACY_INPUT_SHA256,
        legacy_shard_hashes=p["legacy_shard_hashes"], requested_ids_sha256=requested_ids_digest(p),
        paired_slot_diagnostic=p["paired_slot_diagnostic"],
        future_high_acquisition=False, code_sha256=file_sha256(__file__))
    if shard is not None:
        result.update(shard=shard, shards=SHARDS)
    return result


def validate_manifest(manifest, plan_dict, shard=None):
    expected = base_manifest(plan_dict, shard)
    # Code hashes are execution provenance. The committed plan has no circular
    # dependency on its implementation's bytes.
    for key, value in expected.items():
        if key == "code_sha256":
            if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get(key, ""))):
                raise ValueError("missing source execution code hash")
        elif manifest.get(key) != value:
            raise ValueError("documented source manifest: " + key)
    if shard is not None:
        if type(shard) is not int or shard not in range(SHARDS):
            raise ValueError("documented source shard")
        old = manifest.get("legacy_shard", {})
        if (old.get("shard") != shard or old.get("all_legacy_replayed") is not True or
                old.get("manifest_sha256") != plan_dict["legacy_shard_hashes"][str(shard)]["input_manifest"] or
                inventory_digest(old.get("decoded_sha256", {})) != old.get("decoded_inventory_sha256")):
            raise ValueError("legacy source shard manifest")
        if len(old.get("decoded_sha256", {})) != 130 or len(manifest.get("decoded_sha256", {})) != 130:
            raise ValueError("full source shard decoded denominator")
    elif set(manifest.get("source_shards", {})) != {str(i) for i in range(SHARDS)}:
        raise ValueError("assembled source shard provenance")


def validate_outputs(root, manifest):
    root = pathlib.Path(root)
    outputs = manifest.get("outputs", {})
    if not {"reference_sites.csv.gz", "summary.json"} <= set(outputs):
        raise ValueError("source output hashes missing")
    for name, expected in outputs.items():
        if pathlib.PurePosixPath(name).name != name:
            raise ValueError("source output path")
        verified_file(root / name, expected, name)
    for sid, expected in manifest.get("decoded_sha256", {}).items():
        if not re.fullmatch(r"\d{11}", sid):
            raise ValueError("decoded station path")
        verified_file(root / "decoded" / f"{sid}_{YEAR}.csv.gz", expected, "decoded " + sid)
    for name, expected in manifest.get("raw_archive_sha256", {}).items():
        if not re.fullmatch(r"GHCNh_[A-Za-z0-9]{11}_2019\.psv\.gz", name):
            raise ValueError("raw archive path")
        verified_file(root / "raw" / name, expected, "raw " + name)


def reference_frame(path):
    d = read_csv(path)
    d["GHCN_ID"] = d.GHCN_ID.fillna("")
    return d


def validate_reference(d, sites, legacy=None):
    if d.STATION.duplicated().any() or len(d) != len(sites) or set(d.STATION) != set(sites.STATION):
        raise ValueError("all planned source stations must remain in reference")
    needed = META_FIELDS + ["request", "mapping_reason", "status", "downloaded", "source_replay_ok", "legacy_replay_ok"]
    if not set(needed) <= set(d):
        raise ValueError("documented source reference schema")
    z = d.merge(sites[META_FIELDS + ["request", "mapping_reason"]], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for key in META_FIELDS[1:] + ["request", "mapping_reason"]:
        same = (np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10)
                if key in GEO else z[key].eq(z[key + "_plan"]).all())
        if not same:
            raise ValueError("source reference differs from plan: " + key)
    if (not d.year.eq(YEAR).all() or not d.cadence_hours.eq(CADENCE_HOURS).all() or
            not d.decoder.eq(DECODER).all() or not d.status.isin(["ok", "failed"]).all()):
        raise ValueError("documented source year/cadence/policy/status")
    for key in ("request", "downloaded", "source_replay_ok", "legacy_replay_ok"):
        boolean_column(d[key], key)
    successful = d.status.eq("ok")
    if (not d.source_replay_ok.eq(successful).all() or not d.legacy_replay_ok.eq(True).all() or
            (successful & (~d.request | ~d.downloaded)).any() or (d.downloaded & ~d.request).any()):
        raise ValueError("source request/retrieval/replay status")
    expected_state = np.where(~d.request, "not_requested_metadata",
        np.where(successful, "ok", np.where(d.downloaded, "decode_failed", "download_failed")))
    if not d.acquisition_state.eq(expected_state).all():
        raise ValueError("source structural/request failure distinction")
    for prefix in ("sparse", "ref"):
        counts = d[[prefix + "_" + key for key in ("n", "known", "fog", "months")]].to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError("invalid source endpoint counts")
        n, known, fog, months = counts.T
        if (fog > known).any() or (known > n).any() or (months > 12).any():
            raise ValueError("source endpoint count order")
        rate = np.divide(fog, known, out=np.full(len(d), np.nan), where=known > 0)
        coverage = np.divide(known, n, out=np.zeros(len(d)), where=n > 0)
        lower = np.divide(fog, n, out=np.full(len(d), np.nan), where=n > 0)
        upper = np.divide(fog + n - known, n, out=np.full(len(d), np.nan), where=n > 0)
        for key, expected in (("rate", rate), ("coverage", coverage), ("lower", lower), ("upper", upper)):
            if not np.allclose(d[prefix + "_" + key], expected, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError("source endpoint denominator/bounds")
        boolean_column(d[prefix + "_ok"], prefix + "_ok")
        if not d[prefix + "_ok"].eq((n > 0) & (coverage >= .7) & (months >= 10)).all():
            raise ValueError("source endpoint coverage flag")
        if (d.loc[~successful, [prefix + "_known", prefix + "_fog"]].to_numpy() != 0).any():
            raise ValueError("failed source carries observed outcomes")
        pair_prefix = "paired_" + prefix + "_"
        pairs = d[[pair_prefix + key for key in PAIR_FIELDS]].to_numpy(float)
        if not np.isfinite(pairs).all() or (pairs < 0).any() or (pairs != np.floor(pairs)).any():
            raise ValueError("invalid paired diagnostic count")
        q = d[[pair_prefix + key for key in PAIR_FIELDS]].rename(columns=lambda key: key[len(pair_prefix):])
        equalities = {
            "nominal": (q.n, n), "cells": (q[CELL_FIELDS].sum(axis=1), n),
            "old_known": (q.old_known, q[[key for key in CELL_FIELDS if not key.startswith("old_unknown_")]].sum(axis=1)),
            "new_known": (q.new_known, q[[key for key in CELL_FIELDS if not key.endswith("_new_unknown")]].sum(axis=1)),
            "old_fog": (q.old_fog, q[[key for key in CELL_FIELDS if key.startswith("old_positive_")]].sum(axis=1)),
            "new_fog": (q.new_fog, q[[key for key in CELL_FIELDS if key.endswith("_new_positive")]].sum(axis=1)),
            "both_known": (q.both_known, q.agree + q.disagree),
            "agree": (q.agree, q.old_negative_new_negative + q.old_positive_new_positive),
            "disagree": (q.disagree, q.old_negative_new_positive + q.old_positive_new_negative),
            "new_endpoint_known": (q.new_known, known), "new_endpoint_fog": (q.new_fog, fog),
        }
        for key, (left, right) in equalities.items():
            if not np.array_equal(np.asarray(left), np.asarray(right)):
                raise ValueError("paired diagnostic marginal: " + key)
    h, days = hours(YEAR), schedule(YEAR).normalize().unique()
    for row in d.to_dict("records"):
        sparse, reference = masks(h, row["LONGITUDE"], row["LATITUDE"], days)
        if row["sparse_n"] != int(sparse.sum()) or row["ref_n"] != int(reference.sum()):
            raise ValueError("source nominal three-hour lattice")
    if legacy is not None:
        old = legacy.set_index("STATION").loc[d.STATION]
        for prefix in ("sparse", "ref"):
            for key in ("known", "fog", "n"):
                actual = d["paired_" + prefix + "_" + ("old_" if key != "n" else "") + key]
                if not np.array_equal(actual.to_numpy(), old[prefix + "_" + key].to_numpy()):
                    raise ValueError("paired diagnostic legacy marginal replay")


def aggregate_paired(d):
    out = {}
    for prefix in ("sparse", "ref"):
        q = {key: int(d["paired_" + prefix + "_" + key].sum()) for key in PAIR_FIELDS}
        q.update(sites=len(d), joint_known_agreement=q["agree"] / q["both_known"] if q["both_known"] else None,
            old_positive_recovered_fraction=q["old_positive_new_positive"] / q["old_fog"] if q["old_fog"] else None)
        out[prefix] = q
    return out


def support_report(reference, sites):
    validate_reference(reference, sites)
    d = reference
    if len(d) != PLANNED or int(d.request.sum()) != REQUESTED or d.mapping_reason.value_counts().to_dict() != MAPPING_REASONS:
        raise ValueError("fixed 520/292 reference denominator")
    retrieved = d.status.eq("ok")
    dense = d[retrieved & d.ref_ok]
    high = dense[dense.band.eq(2)]
    fraction = int(retrieved.sum()) / REQUESTED
    checks = dict(all_base_stations_retained=len(d) == PLANNED,
        request_denominator_locked=int(d.request.sum()) == REQUESTED,
        all_legacy_replayed=bool(d.legacy_replay_ok.all()), requested_retrieval=fraction >= .8)
    return dict(status=REFERENCE_STATUS, year=YEAR, cadence_hours=CADENCE_HOURS, decoder=DECODER,
        planned=len(d), requested=REQUESTED, metadata_ineligible=PLANNED - REQUESTED,
        retrieved=int(retrieved.sum()), downloaded=int(d.downloaded.sum()),
        retrieval_denominator=REQUESTED, retrieval_fraction=fraction,
        overall_planned_retrieval_fraction=int(retrieved.sum()) / len(d),
        dense=len(dense), dense_zones=int(dense.zone.nunique()), dense_positive=int(dense.ref_fog.gt(0).sum()),
        dense_high1500=len(high), high_zones=int(high.zone.nunique()), high_positive=int(high.ref_fog.gt(0).sum()),
        mapping_reason_counts=MAPPING_REASONS, gate=all(checks.values()), checks=checks, gates=GATES,
        label_design=LABEL_DESIGN, all_legacy_replayed=True, future_high_acquisition=False,
        paired_slot_diagnostics={"all_planned": aggregate_paired(d), "requested": aggregate_paired(d[d.request]),
            "retrieved": aggregate_paired(d[retrieved]), "metadata_ineligible": aggregate_paired(d[~d.request]),
            "requested_high1500": aggregate_paired(d[d.request & d.band.eq(2)])},
        warning="Retrospective harmonization of 2019 source labels; the 2025 target and V0.38 results were already seen. No label-agreement gate or source replacements. The 228 structural exclusions remain explicit; 80% retrieval uses only 292 prelocked requests. Coverage and paired-model support are separate later gates. The future 48 high candidates are not acquired.")


def diagnostic_table(d):
    tables = []
    for prefix in ("sparse", "ref"):
        cols = ["STATION", "GHCN_ID", "request", "mapping_reason", "status", "zone", "band"]
        table = d[cols + ["paired_" + prefix + "_" + key for key in PAIR_FIELDS]].copy()
        table = table.rename(columns={"paired_" + prefix + "_" + key: key for key in PAIR_FIELDS})
        table["scope"] = "sparse3h" if prefix == "sparse" else "reference3h"
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def acquire(plan, frozen, legacy_shard, shard, out, workers=4):
    if type(shard) is not int or shard not in range(SHARDS):
        raise ValueError("source shard")
    p, sites = read_plan(plan)
    legacy, _, legacy_manifest = read_legacy_inputs(frozen)
    validate_plan_geometry(sites, legacy)
    if p["legacy_shard_hashes"] != legacy_manifest["source_shards"]:
        raise ValueError("locked legacy shard hashes")
    old_values, old_manifest = legacy_shard_inputs(legacy_shard, p, sites, legacy, shard)
    selected = sites.sort_values("STATION").iloc[shard::SHARDS]
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = base_manifest(p, shard)
    manifest["legacy_shard"] = old_manifest
    rows, sources, tokens, reasons, provenance = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, row, old_values[row["STATION"]], old_manifest["decoded_sha256"][row["STATION"]], out)
                   for row in selected.to_dict("records")]
        for future in concurrent.futures.as_completed(futures):
            row, source, token, reason, pro = future.result()
            rows.append(row); sources.extend(source); tokens.extend(token); reasons.extend(reason); provenance.append(pro)
            print(json.dumps({key: row[key] for key in ("STATION", "request", "mapping_reason", "status", "ref_known", "ref_n", "ref_ok")}), flush=True)
    d = pd.DataFrame(rows).sort_values("STATION")
    validate_reference(d, selected, legacy)
    summary = dict(status=ACQUIRE_STATUS, year=YEAR, shard=shard, planned=len(d),
        requested=int(d.request.sum()), metadata_ineligible=int((~d.request).sum()),
        downloaded=int(d.downloaded.sum()), retrieved=int(d.status.eq("ok").sum()),
        dense=int(d.ref_ok.sum()), legacy_replayed=int(d.legacy_replay_ok.sum()),
        cadence_hours=CADENCE_HOURS, decoder=DECODER, no_model_fitting=True,
        paired_slot_diagnostics=dict(requested=aggregate_paired(d[d.request]), all_planned=aggregate_paired(d)))
    write_csv(d, out / "reference_sites.csv.gz")
    write_csv(d[META_FIELDS + ["request", "mapping_reason", "status", "downloaded", "acquisition_state", "legacy_replay_ok", "source_replay_ok", "error"]], out / "ledger.csv")
    write_csv(pd.DataFrame(sources, columns=SOURCE_COLUMNS), out / "source_quality_inventory.csv")
    write_csv(pd.DataFrame(tokens, columns=TOKEN_COLUMNS), out / "weather_token_inventory.csv")
    write_csv(pd.DataFrame(reasons, columns=REASON_COLUMNS), out / "unknown_reason_counts.csv")
    write_csv(diagnostic_table(d), out / "paired_slot_counts.csv")
    provenance.sort(key=lambda row: row["STATION"])
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    manifest["decoded_sha256"] = {row["STATION"]: row["decoded_sha256"] for row in provenance}
    manifest["raw_archive_sha256"] = {row["archive"]: row["raw_archive_sha256"] for row in provenance if row["downloaded"]}
    names = ["reference_sites.csv.gz", "summary.json", "ledger.csv", "provenance.json", "source_quality_inventory.csv",
             "weather_token_inventory.csv", "unknown_reason_counts.csv", "paired_slot_counts.csv"]
    manifest["outputs"] = {name: file_sha256(out / name) for name in names}
    validate_manifest(manifest, p, shard)
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary


def assemble(plan, frozen, refs, out):
    p, sites = read_plan(plan)
    legacy, _, _ = read_legacy_inputs(frozen)
    validate_plan_geometry(sites, legacy)
    paths = sorted(pathlib.Path(refs).rglob("reference_sites.csv.gz"))
    if len(paths) != SHARDS:
        raise ValueError("four documented source shards required")
    frames, shard_inputs, seen = [], {}, []
    for path in paths:
        folder = path.parent
        manifest = json.loads((folder / "input_manifest.json").read_text())
        shard = manifest.get("shard")
        validate_manifest(manifest, p, shard)
        validate_outputs(folder, manifest)
        d = reference_frame(path)
        selected = sites.sort_values("STATION").iloc[shard::SHARDS]
        validate_reference(d, selected, legacy)
        if set(manifest["decoded_sha256"]) != set(selected.STATION):
            raise ValueError("decoded source artifact station denominator")
        frames.append(d); seen.append(shard)
        shard_inputs[str(shard)] = {name: file_sha256(folder / name) for name in ("input_manifest.json", "reference_sites.csv.gz", "summary.json", "provenance.json")}
    if sorted(seen) != list(range(SHARDS)):
        raise ValueError("duplicate or missing source shard")
    d = pd.concat(frames, ignore_index=True).sort_values("STATION")
    report = support_report(d, sites)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(d, out / "reference_sites.csv.gz")
    write_csv(diagnostic_table(d), out / "paired_slot_counts.csv")
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    manifest = base_manifest(p)
    manifest["source_shards"] = shard_inputs
    manifest["outputs"] = {name: file_sha256(out / name) for name in ("reference_sites.csv.gz", "paired_slot_counts.csv", "summary.json")}
    validate_manifest(manifest, p)
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    child = sub.add_parser("plan")
    child.add_argument("--snapshot", required=True)
    child.add_argument("--out", required=True)
    child.add_argument("--high-out")
    child = sub.add_parser("acquire")
    for name in ("plan", "frozen", "legacy-shard", "out"):
        child.add_argument("--" + name, required=True)
    child.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    child.add_argument("--workers", type=int, default=4)
    child = sub.add_parser("assemble")
    for name in ("plan", "frozen", "refs", "out"):
        child.add_argument("--" + name, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    globals()[mode](**args)
