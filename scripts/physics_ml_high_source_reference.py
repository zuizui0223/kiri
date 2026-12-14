"""V0.40: acquire the exact 48 high source candidates frozen in V0.39.

The metadata plan replays the V0.39 snapshot and its existing candidate CSV;
there is no new ranking, replacement, or outcome-dependent selection. All 48
sites remain in the ledger, including download/decode failures. Each decoded
archive retains the complete 2019 hourly lattice, including hours outside a
station's recorded history interval. History dates verify identity, not the
outcome denominator.

Labels use the unchanged V0.35 documented GHCNh policy and the V0.38 three-hour
night grid, ON/OFF the 48 sampled dates. Predictors use the separate original
192-slot six-hour calendar. This module retrieves no weather predictors, loads
no models, and does not inspect target outcomes. The downstream source-support
screen must pass before weather acquisition or calibration fitting.
"""
import argparse
import concurrent.futures
import gzip
import io
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd

from scripts import physics_ml_ghcnh_source_reference as harmonized
from scripts.fresh_global_calendar import blocks, outside, zones
from scripts.physics_ml_ghcnh_documented_bridge import freeze_download, parse_successor
from scripts.physics_ml_ghcnh_documented_codes import documented_candidate
from scripts.physics_ml_ghcnh_migration_audit import BASE, VARS
from scripts.physics_ml_ghcnh_mountain_plan import canonical_metadata, forbidden_aliases
from scripts.physics_ml_ghcnh_tagged_bridge import fast_collapse
from scripts.physics_ml_ghcnh_temporal_reference import aliases_for_year
from scripts.physics_ml_three_hour_reference import (
    CADENCE_HOURS, LABEL_DESIGN, digest, file_sha256, hours, inventory_digest,
    masks, read_csv, schedule, three_hour_summaries, verified_file, write_csv,
)
from kiri.satellite_metrics import solar_elevation

YEAR = 2019
SHARDS = 4
PLANNED = 48
NIGHT_QUERIES = 4131
DECODER = "ghcnh_documented_v035"
PLAN_STATUS = "locked_2019_high_source_enrichment_plan"
ACQUIRE_STATUS = "documented_2019_high_source_acquisition"
REFERENCE_STATUS = "documented_2019_high_source_reference_support"
PLAN_SHA256 = "eb0bf6d52e26dff201cd7e5291c064e82da248f14ce97ad06df8094cb93e4c94"
CANDIDATE_SHA256 = "703f30fb27f1bbeba141b8b944ac34dce4094432620c1a1a02cd9a24b15aa40a"
METADATA_SNAPSHOT_SHA256 = "0350a77517176002b3ca2d233f6615bc6f25d625cfe8d3af93fda327d6ebdb53"
GEO = ["LONGITUDE", "LATITUDE", "ELEVATION"]
META_FIELDS = ["STATION", "GHCN_ID", "year", "block", "zone", "band"] + GEO
ENDPOINT_FIELDS = harmonized.ENDPOINT_FIELDS
MAPPING_REASON = "frozen_v039_high_candidate"
GATES = dict(planned_sites=48, prelocked_requested_sites=48, retrieval_fraction=.8,
    minimum_retrieved_sites=39, retrieval_denominator="all 48 frozen V0.39 high candidates",
    reference_known_fraction=.7, months_at_half_known=10, month_known_fraction=.5,
    sparse_known_minimum=30, high_elevation_m=1500,
    acquisition_gate_uses_positive_labels=False)
EXCLUSIONS = dict(original_source_sites=520, target_sites=501,
    original_source_id_overlap=0, original_source_block_overlap=0,
    target_id_overlap=0, target_block_overlap=0, target_ghcn_overlap=0,
    forbidden_ghcn_alias_overlap=0, one_per_2degree_block=True,
    all_outside_original_region=True)
SHARD_OUTPUTS = {"reference_sites.csv.gz", "summary.json", "ledger.csv", "provenance.json",
    "source_quality_inventory.csv", "weather_token_inventory.csv", "unknown_reason_counts.csv"}
ASSEMBLED_OUTPUTS = {"reference_sites.csv.gz", "summary.json", "ledger.csv"}
SOURCE_COLUMNS = harmonized.SOURCE_COLUMNS
TOKEN_COLUMNS = harmonized.TOKEN_COLUMNS
REASON_COLUMNS = harmonized.REASON_COLUMNS


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def plan_sites(p):
    d = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
        "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    d["STATION"] = d.STATION.astype(str)
    d["year"] = YEAR
    return d


def query_frame(p):
    """Label-free 192-slot predictor calendar, filtered by the fixed night rule."""
    if p.get("year") != YEAR:
        raise ValueError("high source predictor year")
    times = pd.DatetimeIndex(pd.to_datetime(p["schedule"], utc=True))
    if not times.equals(schedule(YEAR)):
        raise ValueError("unchanged high source six-hour predictor calendar")
    d = plan_sites(p)
    q = d[META_FIELDS].sort_values("STATION").merge(pd.DataFrame({"slot": times}), how="cross")
    q = q[solar_elevation(q.slot.dt, q.LONGITUDE, q.LATITUDE) <= -5].copy()
    q["nominal_illumination"] = "night"
    q["day"] = q.slot.dt.strftime("%Y-%m-%d")
    q["fog"] = np.nan
    if q.duplicated(["STATION", "slot"]).any():
        raise ValueError("duplicate high source predictor query")
    return q.sort_values(["STATION", "slot"]).reset_index(drop=True)


def query_digest(q):
    keys = q[["STATION", "slot"]].sort_values(["STATION", "slot"]).copy()
    keys["slot"] = keys.slot.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return digest(json.dumps(keys.to_dict("records"), separators=(",", ":")).encode())


def build_plan(snapshot):
    """Reproduce the earlier selection from frozen metadata only; no network."""
    snapshot = pathlib.Path(snapshot)
    previous, raw_candidates = harmonized.build_plan(snapshot)
    if digest(json_bytes(previous)) != harmonized.PLAN_SHA256:
        raise ValueError("V0.39 source plan metadata replay")
    if digest(raw_candidates) != CANDIDATE_SHA256:
        raise ValueError("frozen 48 candidate CSV hash")
    candidates = pd.read_csv(io.BytesIO(raw_candidates), keep_default_na=False,
        dtype={"USAF": str, "WBAN": str, "id": str, "GHCN_ID": str, "block": str, "zone": str})
    if candidates.id.tolist() != previous["future_high_candidates"]["selected_ids"]:
        raise ValueError("unchanged ordered 48 candidate identities")
    raw_history = pd.read_csv(snapshot / "v037/frozen_plan/metadata/legacy_history.csv",
        dtype=str, keep_default_na=False)
    raw_meta = pd.read_csv(snapshot / "v037/frozen_plan/metadata/station_list.csv",
        dtype=str, keep_default_na=False)
    all_history, _, _ = harmonized.history_for_2019(raw_history)
    meta, _ = canonical_metadata(raw_meta)
    base = pd.DataFrame(previous["sites"])
    target = pd.DataFrame(json.loads((snapshot / "v037/frozen_plan/plan.json").read_text())["sites"])
    base_ids, target_ids = set(base.id), set(target.id.astype(str))
    target_gids = set(target.GHCN_ID)
    forbidden = (forbidden_aliases(all_history, meta, base_ids | target_ids) | target_gids |
                 set(base.loc[base.metadata_matches.eq(1), "GHCN_ID"]))
    exclusions = dict(original_source_sites=len(base), target_sites=len(target),
        original_source_id_overlap=int(candidates.id.isin(base_ids).sum()),
        original_source_block_overlap=int(candidates.block.isin(set(base.block)).sum()),
        target_id_overlap=int(candidates.id.isin(target_ids).sum()),
        target_block_overlap=int(candidates.block.isin(set(target.block)).sum()),
        target_ghcn_overlap=int(candidates.GHCN_ID.isin(target_gids).sum()),
        forbidden_ghcn_alias_overlap=int(candidates.GHCN_ID.isin(forbidden).sum()),
        one_per_2degree_block=not candidates.block.duplicated().any(),
        all_outside_original_region=bool(np.all(outside(candidates.LON, candidates.LAT))))
    if exclusions != EXCLUSIONS:
        raise ValueError("frozen high source spatial/identity exclusions")
    records = []
    for index, row in enumerate(candidates.to_dict("records")):
        geometry = dict(STATION=row["id"], GHCN_ID=row["GHCN_ID"], LONGITUDE=float(row["LON"]),
            LATITUDE=float(row["LAT"]), ELEVATION=float(row["ELEV(M)"]))
        aliases = aliases_for_year(geometry, raw_meta, all_history, YEAR)
        if aliases != json.loads(row["alias_json"]) or len(aliases) != row["alias_count"]:
            raise ValueError("frozen candidate year-specific alias replay: " + row["id"])
        records.append(dict(id=row["id"], GHCN_ID=row["GHCN_ID"],
            LON=geometry["LONGITUDE"], LAT=geometry["LATITUDE"], **{"ELEV(M)": geometry["ELEVATION"]},
            block=row["block"], zone=row["zone"], band=2, request=True,
            mapping_reason=MAPPING_REASON, source_key=row["source_key"], aliases_2019=aliases,
            selection_rank=row["rank"], selection_index=index, history_begin=int(row["BEGIN"]),
            history_end=int(row["END"]), station_name=row["STATION NAME"], country=row["CTRY"]))
    p = dict(status=PLAN_STATUS, version="V0.40", study="frozen_high_source_enrichment",
        year=YEAR, planned=PLANNED, requested=PLANNED, decoder=DECODER,
        cadence_hours=CADENCE_HOURS, label_design=LABEL_DESIGN, schedule=previous["schedule"],
        gates=GATES, acquisition_authorized_in="V0.40", legacy_counterpart_required=False,
        prior_plan_sha256=harmonized.PLAN_SHA256, candidate_csv_sha256=CANDIDATE_SHA256,
        metadata_snapshot_sha256=METADATA_SNAPSHOT_SHA256,
        input_sha256=dict(harmonized.SNAPSHOT_INPUT_SHA256), exclusions=exclusions,
        selection=dict(frozen_in="V0.39", new_selection=False, replacements_allowed=False,
            original_candidate_pool=65, selected=PLANNED, zones=6,
            rank_seed=harmonized.FUTURE_RANK_SEED, per_zone_cap=harmonized.FUTURE_CAP,
            selected_ids=candidates.id.tolist(),
            zone_counts={key: int(value) for key, value in candidates.groupby("zone").size().items()}),
        mapping_policy=previous["mapping_policy"], sites=records,
        warning="Retrospective source enrichment after inspecting the 2025 target and V0.39 results. Exactly the previously frozen 48 high sites are requested; no replacements or reranking. Failed and unknown observations retain full annual nominal denominators. Source label eligibility is separate from weather support and the downstream source-only enrichment gate. No model fitting or target-label access occurs in this module.")
    # This cohort's observation coordinates are the frozen 2019 history values.
    p["mapping_policy"] = dict(p["mapping_policy"], observation_geometry="frozen 2019 high-candidate history coordinates")
    q = query_frame(p)
    if len(q) != NIGHT_QUERIES:
        raise ValueError("frozen 4131 high source predictor queries")
    counts = q.groupby("STATION").size().to_dict()
    for row in p["sites"]:
        row["predictor_n"] = int(counts[row["id"]])
    p["predictor_design"] = dict(cadence_hours=6, slots_per_site=192,
        night_solar_elevation_max=-5, night_queries=len(q), query_keys_sha256=query_digest(q),
        outcome_values_used=False)
    return p, q


def plan(snapshot, out, queries_out=None, summary_out=None):
    p, queries = build_plan(snapshot)
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(p))
    summary = dict(status=PLAN_STATUS, planned=PLANNED, requested=PLANNED,
        zones=len(p["selection"]["zone_counts"]), night_queries=len(queries),
        plan_sha256=file_sha256(path), candidate_csv_sha256=CANDIDATE_SHA256,
        query_keys_sha256=query_digest(queries), observation_values_requested=False)
    if queries_out:
        write_csv(queries, queries_out)
        summary["queries_sha256"] = file_sha256(queries_out)
    if summary_out:
        summary_path = pathlib.Path(summary_out)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_bytes(json_bytes(summary))
    print(json.dumps(summary, allow_nan=False), flush=True)
    return p


def read_plan(path):
    p = json.loads(verified_file(path, PLAN_SHA256, "V040 high source plan"))
    expected = dict(status=PLAN_STATUS, version="V0.40", year=YEAR, planned=PLANNED,
        requested=PLANNED, decoder=DECODER, cadence_hours=CADENCE_HOURS,
        label_design=LABEL_DESIGN, gates=GATES, acquisition_authorized_in="V0.40",
        legacy_counterpart_required=False, candidate_csv_sha256=CANDIDATE_SHA256,
        prior_plan_sha256=harmonized.PLAN_SHA256, metadata_snapshot_sha256=METADATA_SNAPSHOT_SHA256,
        input_sha256=harmonized.SNAPSHOT_INPUT_SHA256, exclusions=EXCLUSIONS)
    for key, value in expected.items():
        if p.get(key) != value:
            raise ValueError("locked high source plan: " + key)
    d = plan_sites(p)
    if len(d) != PLANNED or any(d[key].duplicated().any() for key in ("STATION", "GHCN_ID", "block")):
        raise ValueError("fixed 48 high source identities")
    if (not d.STATION.str.fullmatch(r"\d{11}").all() or
            not d.GHCN_ID.str.fullmatch(r"[A-Za-z0-9]{11}").all() or
            not d.request.map(lambda value: type(value) is bool and value).all() or
            not d.mapping_reason.eq(MAPPING_REASON).all()):
        raise ValueError("fixed high source request identity")
    if (not np.isfinite(d[GEO].to_numpy(float)).all() or not d.LONGITUDE.between(-180, 180).all() or
            not d.LATITUDE.between(-90, 90).all() or not d.ELEVATION.between(1500, 5000).all() or
            not d.band.eq(2).all() or not np.all(outside(d.LONGITUDE, d.LATITUDE)) or
            not pd.Series(blocks(d.LONGITUDE, d.LATITUDE), index=d.index).eq(d.block).all() or
            not pd.Series(zones(d.LONGITUDE, d.LATITUDE), index=d.index).eq(d.zone).all()):
        raise ValueError("frozen high source geometry")
    if not d.history_begin.le(20191231).all() or not d.history_end.ge(20190101).all():
        raise ValueError("high source 2019 history identity overlap")
    selection = p["selection"]
    if (selection.get("frozen_in") != "V0.39" or selection.get("new_selection") is not False or
            selection.get("replacements_allowed") is not False or selection.get("selected") != PLANNED or
            selection.get("rank_seed") != harmonized.FUTURE_RANK_SEED or
            selection.get("selected_ids") != d.STATION.tolist() or
            selection.get("zone_counts") != d.groupby("zone").size().to_dict()):
        raise ValueError("unchanged V039 high selection")
    for index, row in enumerate(d.to_dict("records")):
        if (row["source_key"] != f"hourly/access/by-year/{YEAR}/psv/GHCNh_{row['GHCN_ID']}_{YEAR}.psv" or
                row["selection_index"] != index or
                row["selection_rank"] != digest((harmonized.FUTURE_RANK_SEED + row["STATION"]).encode())):
            raise ValueError("high source key/rank identity")
        aliases = row["aliases_2019"]
        if not isinstance(aliases, dict) or any(
                not ((kind == "WMO" and re.fullmatch(r"WMO-\d{5}", name)) or
                     (kind == "ICAO" and re.fullmatch(r"ICAO-[A-Z][A-Z0-9]{3}", name)))
                for name, kind in aliases.items()):
            raise ValueError("high source documented year-specific aliases")
    q = query_frame(p)
    expected_predictors = dict(cadence_hours=6, slots_per_site=192, night_solar_elevation_max=-5,
        night_queries=NIGHT_QUERIES, query_keys_sha256=query_digest(q), outcome_values_used=False)
    if (len(q) != NIGHT_QUERIES or p.get("predictor_design") != expected_predictors or
            not d.predictor_n.eq(d.STATION.map(q.groupby("STATION").size())).all()):
        raise ValueError("high source predictor query inventory")
    return p, d


def hourly_flags(r):
    d = harmonized.hourly_flags(r)
    d["year"] = YEAR
    return d


def endpoint_row(r, values, status, downloaded, acquisition_state):
    row = dict(**{key: r[key] for key in META_FIELDS}, request=True,
        mapping_reason=MAPPING_REASON, cadence_hours=CADENCE_HOURS, decoder=DECODER,
        status=status, downloaded=bool(downloaded), acquisition_state=acquisition_state,
        source_replay_ok=status == "ok", error="",
        **three_hour_summaries(hours(YEAR), values, r["LONGITUDE"], r["LATITUDE"],
            schedule(YEAR).normalize().unique()))
    row["label_eligible"] = bool(status == "ok" and row["ref_ok"] and
        row["sparse_known"] >= GATES["sparse_known_minimum"])
    return row


def station_reference(r, d):
    """Unchanged V039 documented decoding, without a fabricated legacy pair."""
    candidate = documented_candidate(d, r, r["aliases_2019"], year=YEAR)
    reasons, sources, tokens = harmonized.record_diagnostics(d, r, r["aliases_2019"])
    candidate["unknown_reason"] = reasons.loc[candidate.index]
    candidate.loc[candidate.fog_candidate.notna(), "unknown_reason"] = "known"
    candidate.loc[candidate.fog_candidate.isna() & candidate.unknown_reason.eq("candidate_record"), "unknown_reason"] = "fog_definition_unknown"
    reasons.loc[candidate.index] = candidate.unknown_reason
    candidate = fast_collapse(candidate).sort_values(["offset", "time", "report_type"]).drop_duplicates("slot")
    candidate.loc[candidate.duplicate_conflict.eq(True), "unknown_reason"] = "duplicate_conflict"
    if candidate.slot.duplicated().any():
        raise ValueError("duplicate decoded high source hour")
    hourly = candidate.set_index("slot").reindex(hours(YEAR))
    hourly.index.name = "slot"
    hourly["unknown_reason"] = hourly.unknown_reason.fillna("no_supported_routine_report")
    row = endpoint_row(r, hourly.fog_candidate.to_numpy(float), "ok", True, "ok")
    row.update(raw_records=len(d), decoded_hourly_records=len(candidate),
        raw_source999_visibility=int(d.visibility_Source_Code.eq("999").sum()),
        raw_au_present=int(d[[field for field in VARS if "_AU" in field and field in d]].ne("").any(axis=1).sum()))
    hourly = hourly.rename(columns={"fog_candidate": "fog"}).reset_index()
    for key, values in hourly_flags(r).items():
        hourly[key] = values
    reason_rows = []
    for month in range(1, 13):
        for reason, count in reasons[d.time.dt.month.eq(month)].value_counts().items():
            reason_rows.append(dict(STATION=r["STATION"], scope="raw_records", month=month, reason=reason, count=int(count)))
        for scope in ("sparse3h", "reference3h"):
            q = hourly[hourly[scope] & hourly.slot.dt.month.eq(month)]
            for reason, count in q.unknown_reason.value_counts().items():
                reason_rows.append(dict(STATION=r["STATION"], scope=scope, month=month, reason=reason, count=int(count)))
    return row, hourly, sources, tokens, reason_rows


def failed_station(r, error=None, downloaded=False):
    state = "decode_failed" if downloaded else "download_failed"
    hourly = hourly_flags(r)
    hourly["fog"] = np.nan
    hourly["unknown_reason"] = state
    row = endpoint_row(r, hourly.fog.to_numpy(float), "failed", downloaded, state)
    row.update(error=repr(error) if error is not None else "", raw_records=0,
        decoded_hourly_records=0, raw_source999_visibility=0, raw_au_present=0)
    reasons = []
    for month in range(1, 13):
        for scope in ("sparse3h", "reference3h"):
            count = int((hourly[scope] & hourly.slot.dt.month.eq(month)).sum())
            if count:
                reasons.append(dict(STATION=r["STATION"], scope=scope, month=month, reason=state, count=count))
    return row, hourly, [], [], reasons


def worker(r, out):
    out = pathlib.Path(out)
    provenance = dict(STATION=r["STATION"], GHCN_ID=r["GHCN_ID"], year=YEAR,
        decoder=DECODER, request=True, aliases=r["aliases_2019"], status="failed", downloaded=False)
    try:
        raw, captured = freeze_download(BASE + "/" + r["source_key"],
            out / "raw" / f"GHCNh_{r['GHCN_ID']}_{YEAR}.psv.gz")
        provenance.update(captured, downloaded=True)
        provenance["raw_archive_sha256"] = file_sha256(out / "raw" / captured["archive"])
        provenance["raw_sidecar_sha256"] = file_sha256(out / "raw" / (captured["archive"] + ".json"))
        result = station_reference(r, parse_successor(raw, r["STATION"], r["GHCN_ID"], YEAR))
        provenance["status"] = "ok"
    except Exception as error:
        provenance["error"] = repr(error)
        result = failed_station(r, error, provenance["downloaded"])
    row, hourly, sources, tokens, reasons = result
    path = out / "decoded" / f"{r['STATION']}_{YEAR}.csv.gz"
    write_csv(hourly, path)
    provenance.update(decoded_archive=path.name, decoded_sha256=file_sha256(path),
        acquisition_state=row["acquisition_state"], source_replay_ok=row["source_replay_ok"])
    return row, sources, tokens, reasons, provenance


def reference_frame(path):
    return read_csv(path)


def validate_reference(d, sites):
    required = META_FIELDS + ["request", "mapping_reason", "status", "downloaded", "source_replay_ok",
        "acquisition_state", "cadence_hours", "decoder", "label_eligible"]
    required += [prefix + "_" + key for prefix in ("sparse", "ref") for key in ENDPOINT_FIELDS]
    if not set(required) <= set(d):
        raise ValueError("high source reference schema")
    if d.STATION.duplicated().any() or len(d) != len(sites) or set(d.STATION) != set(sites.STATION):
        raise ValueError("all planned high source stations must remain")
    z = d.merge(sites[META_FIELDS + ["request", "mapping_reason"]], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for key in META_FIELDS[1:] + ["request", "mapping_reason"]:
        same = (np.allclose(z[key], z[key + "_plan"], rtol=0, atol=1e-10)
                if key in GEO else z[key].eq(z[key + "_plan"]).all())
        if not same:
            raise ValueError("high source reference differs from plan: " + key)
    if (not d.year.eq(YEAR).all() or not d.cadence_hours.eq(CADENCE_HOURS).all() or
            not d.decoder.eq(DECODER).all() or not d.status.isin(["ok", "failed"]).all() or
            not d.request.eq(True).all() or not d.band.eq(2).all()):
        raise ValueError("high source year/cadence/policy/status")
    for key in ("request", "downloaded", "source_replay_ok", "label_eligible"):
        harmonized.boolean_column(d[key], key)
    ok = d.status.eq("ok")
    if not d.source_replay_ok.eq(ok).all() or (ok & ~d.downloaded).any():
        raise ValueError("high source retrieval/replay status")
    state = np.where(ok, "ok", np.where(d.downloaded, "decode_failed", "download_failed"))
    if not d.acquisition_state.eq(state).all():
        raise ValueError("high source acquisition failure distinction")
    for prefix in ("sparse", "ref"):
        counts = d[[prefix + "_" + key for key in ("n", "known", "fog", "months")]].to_numpy(float)
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.floor(counts)).any():
            raise ValueError("invalid high source endpoint counts")
        n, known, fog, months = counts.T
        if (fog > known).any() or (known > n).any() or (months > 12).any():
            raise ValueError("high source endpoint count order")
        rate = np.divide(fog, known, out=np.full(len(d), np.nan), where=known > 0)
        coverage = np.divide(known, n, out=np.zeros(len(d)), where=n > 0)
        lower = np.divide(fog, n, out=np.full(len(d), np.nan), where=n > 0)
        upper = np.divide(fog + n - known, n, out=np.full(len(d), np.nan), where=n > 0)
        for key, expected in (("rate", rate), ("coverage", coverage), ("lower", lower), ("upper", upper)):
            if not np.allclose(d[prefix + "_" + key], expected, rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError("high source endpoint denominator/bounds")
        harmonized.boolean_column(d[prefix + "_ok"], prefix + "_ok")
        if not d[prefix + "_ok"].eq((n > 0) & (coverage >= .7) & (months >= 10)).all():
            raise ValueError("high source endpoint coverage flag")
        if (d.loc[~ok, [prefix + "_known", prefix + "_fog", prefix + "_months"]].to_numpy() != 0).any():
            raise ValueError("failed high source carries observed outcomes")
    expected_eligible = ok & d.ref_ok & d.sparse_known.ge(GATES["sparse_known_minimum"])
    if not d.label_eligible.eq(expected_eligible).all():
        raise ValueError("high source independent sparse/dense label eligibility")
    h, days = hours(YEAR), schedule(YEAR).normalize().unique()
    for row in d.to_dict("records"):
        sparse, reference = masks(h, row["LONGITUDE"], row["LATITUDE"], days)
        if row["sparse_n"] != int(sparse.sum()) or row["ref_n"] != int(reference.sum()):
            raise ValueError("high source full annual three-hour denominator")


def validate_hourly(d, row):
    h = hours(YEAR)
    if (len(d) != len(h) or not pd.DatetimeIndex(d.slot).equals(h) or
            not d.STATION.eq(row["STATION"]).all() or not d.GHCN_ID.eq(row["GHCN_ID"]).all() or
            not d.year.eq(YEAR).all()):
        raise ValueError("decoded high source full annual identity")
    expected_flags = hourly_flags(row)
    for field in ("night", "sparse3h", "reference3h"):
        harmonized.boolean_column(d[field], field)
        if not d[field].eq(expected_flags[field]).all():
            raise ValueError("decoded high source nominal masks")
    expected = three_hour_summaries(h, d.fog.to_numpy(float), row["LONGITUDE"], row["LATITUDE"],
        schedule(YEAR).normalize().unique())
    for key, value in expected.items():
        if not np.isclose(row[key], value, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError("decoded high source endpoint replay: " + key)
    if d.unknown_reason.isna().any() or d.loc[d.fog.notna(), "unknown_reason"].ne("known").any():
        raise ValueError("decoded high source known/reason provenance")
    if row["status"] != "ok" and d.fog.notna().any():
        raise ValueError("failed high source decoded observations")


def count_support(d):
    eligible = d[d.label_eligible]
    dense = d[d.status.eq("ok") & d.ref_ok]
    result = dict(planned=len(d), requested=int(d.request.sum()), downloaded=int(d.downloaded.sum()),
        retrieved=int(d.status.eq("ok").sum()), dense=len(dense), dense_zones=int(dense.zone.nunique()),
        eligible=len(eligible), eligible_zones=int(eligible.zone.nunique()))
    for prefix, label in (("sparse", "sparse"), ("ref", "dense")):
        positive = eligible[eligible[prefix + "_fog"].gt(0)]
        result["eligible_" + label + "_positive"] = len(positive)
        result["eligible_" + label + "_positive_zones"] = int(positive.zone.nunique())
    return result


def support_report(reference, sites):
    validate_reference(reference, sites)
    if len(reference) != PLANNED or int(reference.request.sum()) != PLANNED:
        raise ValueError("fixed 48 high source reference denominator")
    counts = count_support(reference)
    fraction = counts["retrieved"] / PLANNED
    checks = dict(all48_retained=len(reference) == PLANNED,
        requested_retrieval=counts["retrieved"] >= GATES["minimum_retrieved_sites"])
    return dict(status=REFERENCE_STATUS, year=YEAR, cadence_hours=CADENCE_HOURS,
        decoder=DECODER, **counts, retrieval_denominator=PLANNED, retrieval_fraction=fraction,
        gate=all(checks.values()), checks=checks, gates=GATES, label_design=LABEL_DESIGN,
        eligibility_rule="status ok AND ref_ok AND sparse_known >= 30",
        no_model_fitting=True, no_weather_acquisition=True,
        warning="Acquisition success alone does not authorize weather or fitting. All 48 sites remain; positive labels do not control this gate. The downstream screen must combine label-eligible additions with the frozen V0.39 common cohort and pass its predeclared source-support gate. This is retrospective source enrichment after the target was inspected.")


def selected_sites(p, shard):
    if type(shard) is not int or shard not in range(SHARDS):
        raise ValueError("high source shard")
    return plan_sites(p).sort_values("STATION").iloc[shard::SHARDS]


def base_manifest(p, shard=None):
    result = dict(status=ACQUIRE_STATUS if shard is not None else REFERENCE_STATUS,
        year=YEAR, decoder=DECODER, cadence_hours=CADENCE_HOURS, planned=PLANNED, requested=PLANNED,
        plan_sha256=PLAN_SHA256, candidate_csv_sha256=CANDIDATE_SHA256,
        prior_plan_sha256=harmonized.PLAN_SHA256, metadata_snapshot_sha256=METADATA_SNAPSHOT_SHA256,
        input_sha256=p["input_sha256"], label_design=LABEL_DESIGN, gates=GATES,
        requested_ids_sha256=digest(json.dumps(sorted(row["id"] for row in p["sites"]), separators=(",", ":")).encode()),
        predictor_design=p["predictor_design"], legacy_counterpart_required=False,
        code_sha256=file_sha256(__file__))
    if shard is not None:
        selected = selected_sites(p, shard)
        result.update(shard=shard, shards=SHARDS, shard_planned=len(selected),
            aliases_sha256=inventory_digest(dict(zip(selected.STATION, selected.aliases_2019))))
    return result


def validate_manifest(manifest, plan_dict, shard=None):
    for key, value in base_manifest(plan_dict, shard).items():
        if key == "code_sha256":
            if not re.fullmatch(r"[0-9a-f]{64}", str(manifest.get(key, ""))):
                raise ValueError("high source execution code hash")
        elif manifest.get(key) != value:
            raise ValueError("high source manifest: " + key)
    outputs = SHARD_OUTPUTS if shard is not None else ASSEMBLED_OUTPUTS
    if set(manifest.get("outputs", {})) != outputs:
        raise ValueError("high source output inventory")
    if shard is not None:
        selected = selected_sites(plan_dict, shard)
        if set(manifest.get("decoded_sha256", {})) != set(selected.STATION):
            raise ValueError("all high source shard decoded files required")
        raw = manifest.get("raw_archive_sha256", {})
        allowed = {f"GHCNh_{gid}_{YEAR}.psv.gz" for gid in selected.GHCN_ID}
        if (not set(raw) <= allowed or
                set(manifest.get("raw_sidecar_sha256", {})) != set(raw) or
                set(manifest.get("raw_uncompressed_sha256", {})) != set(raw)):
            raise ValueError("high source raw provenance inventory")
    else:
        if set(manifest.get("source_shards", {})) != {str(i) for i in range(SHARDS)}:
            raise ValueError("four high source shard inputs required")
        for item in manifest["source_shards"].values():
            if set(item) != {"input_manifest.json", "reference_sites.csv.gz", "summary.json", "provenance.json"}:
                raise ValueError("high source assembled shard provenance")
            if not all(re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in item.values()):
                raise ValueError("high source assembled shard hashes")


def validate_outputs(root, manifest):
    root = pathlib.Path(root)
    for name, expected in manifest.get("outputs", {}).items():
        if pathlib.PurePosixPath(name).name != name:
            raise ValueError("high source output path")
        verified_file(root / name, expected, name)
    if "shard" not in manifest:
        return
    rows = reference_frame(root / "reference_sites.csv.gz").set_index("STATION", drop=False)
    provenance = json.loads((root / "provenance.json").read_text())
    if len(provenance) != len(rows) or {r["STATION"] for r in provenance} != set(rows.index):
        raise ValueError("all high source provenance receipts required")
    if inventory_digest({r["STATION"]: r["aliases"] for r in provenance}) != manifest["aliases_sha256"]:
        raise ValueError("frozen high source alias provenance")
    downloaded = [r for r in provenance if r["downloaded"]]
    if {r["archive"]: r["raw_archive_sha256"] for r in downloaded} != manifest["raw_archive_sha256"]:
        raise ValueError("downloaded high source raw receipts")
    for pro in provenance:
        sid = pro["STATION"]
        row = rows.loc[sid]
        if not re.fullmatch(r"\d{11}", sid):
            raise ValueError("high source decoded path")
        for key in ("GHCN_ID", "year", "decoder", "request", "status", "downloaded", "acquisition_state", "source_replay_ok"):
            if pro.get(key) != row[key]:
                raise ValueError("high source receipt/reference identity: " + key)
        decoded_name = f"{sid}_{YEAR}.csv.gz"
        if pro["decoded_archive"] != decoded_name or pro["decoded_sha256"] != manifest["decoded_sha256"][sid]:
            raise ValueError("high source decoded receipt")
        decoded_path = root / "decoded" / decoded_name
        verified_file(decoded_path, pro["decoded_sha256"], "decoded " + sid)
        validate_hourly(read_csv(decoded_path), row)
        if not pro["downloaded"]:
            continue
        name = f"GHCNh_{row['GHCN_ID']}_{YEAR}.psv.gz"
        url = f"{BASE}/hourly/access/by-year/{YEAR}/psv/GHCNh_{row['GHCN_ID']}_{YEAR}.psv"
        if pro["archive"] != name or pro["url"] != url:
            raise ValueError("high source raw station-year identity")
        raw = gzip.decompress(verified_file(root / "raw" / name, pro["raw_archive_sha256"], "raw " + sid))
        if len(raw) != pro["bytes"] or digest(raw) != pro["sha256"] or pro["sha256"] != manifest["raw_uncompressed_sha256"][name]:
            raise ValueError("high source original response bytes")
        if pro["raw_sidecar_sha256"] != manifest["raw_sidecar_sha256"][name]:
            raise ValueError("high source raw receipt hash")
        sidecar = json.loads(verified_file(root / "raw" / (name + ".json"), pro["raw_sidecar_sha256"], "raw receipt " + sid))
        if any(pro.get(key) != value for key, value in sidecar.items()):
            raise ValueError("high source original response receipt")


def write_ledger(d, out):
    fields = META_FIELDS + ["request", "mapping_reason", "status", "downloaded", "acquisition_state",
        "source_replay_ok", "label_eligible", "error"]
    write_csv(d[fields], out / "ledger.csv")


def acquire(plan, shard, out, workers=4):
    p, _ = read_plan(plan)
    selected = selected_sites(p, shard)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, sources, tokens, reasons, provenance = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, row, out) for row in selected.to_dict("records")]
        for future in concurrent.futures.as_completed(futures):
            row, source, token, reason, pro = future.result()
            rows.append(row); sources.extend(source); tokens.extend(token); reasons.extend(reason); provenance.append(pro)
            print(json.dumps({key: row[key] for key in ("STATION", "status", "ref_known", "ref_n", "ref_ok", "label_eligible")}), flush=True)
    d = pd.DataFrame(rows).sort_values("STATION")
    validate_reference(d, selected)
    summary = dict(status=ACQUIRE_STATUS, year=YEAR, shard=shard, shards=SHARDS,
        cadence_hours=CADENCE_HOURS, decoder=DECODER, no_model_fitting=True,
        no_weather_acquisition=True, **count_support(d))
    write_csv(d, out / "reference_sites.csv.gz")
    write_ledger(d, out)
    for records, columns, keys, name in (
            (sources, SOURCE_COLUMNS, ["STATION", "field", "source", "quality"], "source_quality_inventory.csv"),
            (tokens, TOKEN_COLUMNS, ["STATION", "field", "raw_token", "adapted_token"], "weather_token_inventory.csv"),
            (reasons, REASON_COLUMNS, ["STATION", "scope", "month", "reason"], "unknown_reason_counts.csv")):
        write_csv(pd.DataFrame(records, columns=columns).sort_values(keys), out / name)
    provenance.sort(key=lambda row: row["STATION"])
    (out / "provenance.json").write_bytes(json_bytes(provenance))
    (out / "summary.json").write_bytes(json_bytes(summary))
    manifest = base_manifest(p, shard)
    manifest["decoded_sha256"] = {row["STATION"]: row["decoded_sha256"] for row in provenance}
    for field, receipt in (("raw_archive_sha256", "raw_archive_sha256"),
                           ("raw_sidecar_sha256", "raw_sidecar_sha256"),
                           ("raw_uncompressed_sha256", "sha256")):
        manifest[field] = {row["archive"]: row[receipt] for row in provenance if row["downloaded"]}
    manifest["outputs"] = {name: file_sha256(out / name) for name in sorted(SHARD_OUTPUTS)}
    validate_manifest(manifest, p, shard)
    (out / "input_manifest.json").write_bytes(json_bytes(manifest))
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary


def assemble(plan, refs, out):
    p, sites = read_plan(plan)
    paths = sorted(pathlib.Path(refs).rglob("reference_sites.csv.gz"))
    if len(paths) != SHARDS:
        raise ValueError("four high source acquisition shards required")
    frames, shard_inputs, seen = [], {}, []
    for path in paths:
        folder = path.parent
        manifest = json.loads((folder / "input_manifest.json").read_text())
        shard = manifest.get("shard")
        selected = selected_sites(p, shard)
        validate_manifest(manifest, p, shard)
        validate_outputs(folder, manifest)
        d = reference_frame(path)
        validate_reference(d, selected)
        frames.append(d); seen.append(shard)
        shard_inputs[str(shard)] = {name: file_sha256(folder / name) for name in
            ("input_manifest.json", "reference_sites.csv.gz", "summary.json", "provenance.json")}
    if sorted(seen) != list(range(SHARDS)):
        raise ValueError("duplicate or missing high source shard")
    d = pd.concat(frames, ignore_index=True).sort_values("STATION")
    report = support_report(d, sites)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(d, out / "reference_sites.csv.gz")
    write_ledger(d, out)
    (out / "summary.json").write_bytes(json_bytes(report))
    manifest = base_manifest(p)
    manifest["source_shards"] = shard_inputs
    manifest["outputs"] = {name: file_sha256(out / name) for name in sorted(ASSEMBLED_OUTPUTS)}
    validate_manifest(manifest, p)
    (out / "input_manifest.json").write_bytes(json_bytes(manifest))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as handle:
            handle.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    child = sub.add_parser("plan")
    for name in ("snapshot", "out"):
        child.add_argument("--" + name, required=True)
    child.add_argument("--queries-out")
    child.add_argument("--summary-out")
    child = sub.add_parser("acquire")
    child.add_argument("--plan", required=True)
    child.add_argument("--shard", required=True, type=int, choices=range(SHARDS))
    child.add_argument("--out", required=True)
    child.add_argument("--workers", type=int, default=4)
    child = sub.add_parser("assemble")
    for name in ("plan", "refs", "out"):
        child.add_argument("--" + name, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    globals()[mode](**args)
