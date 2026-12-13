"""V0.36 metadata-only successor archive plan for the frozen 2025 mountain test.

No station observation values are read. A station-year file is only evidence of
file presence, never of full-year coverage. V0.30 calendar, geographic exclusions,
altitude bands, deterministic order and per-zone caps are retained.
"""
import argparse
import hashlib
import json
import pathlib
import re
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from scripts import global_visibility as gv
from scripts.fresh_global_calendar import blocks, zones, outside

BASE = "https://noaa-ghcnh-pds.s3.amazonaws.com"
YEAR = 2025
PREFIX = "hourly/access/by-year/2025/psv/"
CAP = {2: 24, 1: 8, 0: 6}
LAT_TOL = .001
LON_TOL = .001
ELEV_TOL = 10.
INPUT_HASHES = {
    "frozen_plan": "8c70a012dcbc62aae3c6831efa57abb1f9a957ea88e320e9ac6a340f20dfd53f",
    "history": "1994747ab4af1b97e63adb434b4d0d022f2daee76f0c144ea9ab46be2d906604",
    "metadata": "812ea50bd5efd1b9cc09d5800c55825b3d43b3c5aa75ab17b2848f43b1bfaaef",
}


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical_history(raw):
    """Collapse identical duplicate metadata only; reject ambiguous identifiers."""
    h = raw.copy()
    required = {"USAF", "WBAN", "ICAO", "LAT", "LON", "ELEV(M)", "BEGIN", "END"}
    if not required <= set(h):
        raise ValueError("legacy history schema")
    h["id"] = h.USAF.str.strip().str.zfill(6) + h.WBAN.str.strip().str.zfill(5)
    h["ICAO"] = h.ICAO.str.strip().str.upper()
    for k in ("LAT", "LON", "ELEV(M)", "BEGIN", "END"):
        h[k] = pd.to_numeric(h[k], errors="coerce")
    valid = h.id.str.fullmatch(r"\d{11}") & h.LAT.between(-90, 90) & h.LON.between(-180, 180)
    valid &= np.isfinite(h[["LAT", "LON", "ELEV(M)"]].to_numpy(float)).all(axis=1)
    all_valid = h[valid].copy()
    current = all_valid[all_valid.BEGIN.le(20250101) & all_valid.END.ge(20250101) &
                        all_valid["ELEV(M)"].between(-100, 5000)].copy()
    identity = ["LAT", "LON", "ELEV(M)", "ICAO"]
    ambiguous = set(current.groupby("id")[identity].nunique(dropna=False).gt(1).any(axis=1).loc[lambda s: s].index)
    current = current[~current.id.isin(ambiguous)].drop_duplicates(["id"] + identity).drop_duplicates("id")
    return all_valid, current, ambiguous


def canonical_metadata(raw):
    m = raw.copy()
    required = {"GHCN_ID", "LATITUDE", "LONGITUDE", "ELEVATION", "WMO_ID", "ICAO"}
    if not required <= set(m):
        raise ValueError("successor metadata schema")
    for k in ("GHCN_ID", "WMO_ID", "ICAO"):
        m[k] = m[k].str.strip()
    m["ICAO"] = m.ICAO.str.upper()
    for k in ("LATITUDE", "LONGITUDE", "ELEVATION"):
        m[k] = pd.to_numeric(m[k], errors="coerce")
    valid = m.GHCN_ID.str.fullmatch(r"[A-Za-z0-9]{11}") & m.LATITUDE.between(-90, 90) & m.LONGITUDE.between(-180, 180)
    valid &= np.isfinite(m[["LATITUDE", "LONGITUDE", "ELEVATION"]].to_numpy(float)).all(axis=1)
    m = m[valid].copy()
    identity = ["LATITUDE", "LONGITUDE", "ELEVATION", "WMO_ID", "ICAO"]
    bad = set(m.groupby("GHCN_ID")[identity].nunique(dropna=False).gt(1).any(axis=1).loc[lambda s: s].index)
    m = m[~m.GHCN_ID.isin(bad)].drop_duplicates(["GHCN_ID"] + identity).drop_duplicates("GHCN_ID")
    return m.reset_index(drop=True), bad


def geographic_matches(history, metadata):
    """Exact tolerances after a fast, dateline-aware spatial candidate lookup."""
    if metadata.empty:
        return [tuple() for _ in range(len(history))]
    lon = (metadata.LONGITUDE.to_numpy(float) + 180) % 360 - 180
    lat = metadata.LATITUDE.to_numpy(float)
    points = np.concatenate([np.column_stack([lon + shift, lat]) for shift in (-360., 0., 360.)])
    lookup = np.tile(np.arange(len(metadata)), 3)
    tree = cKDTree(points)
    queries = np.column_stack([(history.LON.to_numpy(float) + 180) % 360 - 180, history.LAT.to_numpy(float)])
    candidates = tree.query_ball_point(queries, r=np.hypot(LON_TOL, LAT_TOL) + 1e-12)
    result = []
    for r, hits in zip(history.to_dict("records"), candidates):
        i = np.unique(lookup[hits])
        q = metadata.iloc[i]
        good = ((q.LATITUDE - r["LAT"]).abs().le(LAT_TOL + 1e-12) &
                ((q.LONGITUDE - r["LON"] + 180) % 360 - 180).abs().le(LON_TOL + 1e-12) &
                (q.ELEVATION - r["ELEV(M)"]).abs().le(ELEV_TOL + 1e-12))
        result.append(tuple(sorted(q.loc[good, "GHCN_ID"].unique())))
    return result


def forbidden_aliases(all_history, metadata, excluded_ids):
    old = all_history[all_history.id.isin(excluded_ids)].copy()
    forbidden = set(gid for group in geographic_matches(old, metadata) for gid in group)
    # Exclude all potentially identical successor records even when the former
    # station moved or more than one successor shares its original identifier.
    usa = old.USAF.str.strip().str.zfill(6)
    wmo = set(usa[usa.str.fullmatch(r"\d{5}0")].str[:5])
    icao = set(old.loc[old.ICAO.str.fullmatch(r"[A-Z][A-Z0-9]{3}"), "ICAO"])
    forbidden.update(metadata.loc[metadata.WMO_ID.isin(wmo) | metadata.ICAO.isin(icao), "GHCN_ID"])
    return forbidden


def choose(h, excluded_ids, excluded_blocks):
    q = h.copy()
    q["block"] = blocks(q.LON, q.LAT)
    q["zone"] = zones(q.LON, q.LAT)
    q = q[outside(q.LON, q.LAT) & ~q.id.isin(excluded_ids) & ~q.block.isin(excluded_blocks)].copy()
    q["band"] = np.select([q["ELEV(M)"].ge(1500), q["ELEV(M)"].ge(500)], [2, 1], default=0)
    q["rank"] = q.id.map(lambda x: sha256(("kiri-ml-v030-2025:" + x).encode()))
    q = q.sort_values(["band", "rank"], ascending=[False, True]).drop_duplicates("block")
    q["cap"] = q.band.map(CAP)
    return q[q.groupby(["zone", "band"]).cumcount() < q.cap].copy()


def support_stages(crosswalk, excluded_ids, excluded_blocks):
    """Metadata-only support counts; these are not outcome-based exclusions."""
    q = crosswalk.copy()
    result = {}
    def record(name, frame):
        high = frame[frame["ELEV(M)"].ge(1500)]
        result[name] = dict(sites=len(frame), high1500=len(high), high_zones=len(set(zones(high.LON, high.LAT))))
    record("current_history", q)
    for name, keep in (
        ("unique_geometry", lambda x: x.metadata_matches.eq(1)),
        ("one_to_one", lambda x: ~x.nonunique_reverse_match),
        ("year_file_present", lambda x: x.year_file_present),
        ("not_prior_ghcn_alias", lambda x: ~x.prior_GHCN_alias),
        ("not_prior_old_id", lambda x: ~x.id.isin(excluded_ids)),
        ("not_prior_block", lambda x: ~pd.Series(blocks(x.LON, x.LAT), index=x.index).isin(excluded_blocks)),
        ("outside_original_region", lambda x: outside(x.LON, x.LAT)),
    ):
        q = q[keep(q)].copy()
        record(name, q)
    record("selected", choose(q, excluded_ids, excluded_blocks))
    return result


def inventory(out):
    """Save every listing response; this function never requests station data."""
    out.mkdir(parents=True, exist_ok=True)
    token = None
    entries = {}
    pages = []
    with gv.session() as session:
        for page in range(100):
            params = {"list-type": "2", "prefix": PREFIX, "max-keys": "1000"}
            if token:
                params["continuation-token"] = token
            response = gv.get(session, BASE, params=params)
            raw = response.content
            p = out / f"page_{page:03d}.xml"
            p.write_bytes(raw)
            root = ET.fromstring(raw)
            for record in root.findall("{*}Contents"):
                key = record.findtext("{*}Key") or ""
                match = re.fullmatch(re.escape(PREFIX) + r"GHCNh_([A-Za-z0-9]{11})_2025\.psv", key)
                if not match:
                    continue
                gid = match[1]
                if gid in entries:
                    raise ValueError("duplicate station-year inventory entry")
                entries[gid] = dict(key=key, size=int(record.findtext("{*}Size") or 0),
                                    etag=record.findtext("{*}ETag"), last_modified=record.findtext("{*}LastModified"))
            pages.append(dict(file=p.name, bytes=len(raw), sha256=sha256(raw), url=response.url))
            next_token = root.findtext("{*}NextContinuationToken")
            if not next_token:
                if root.findtext("{*}IsTruncated") == "true":
                    raise ValueError("truncated inventory without continuation")
                break
            if next_token == token:
                raise ValueError("repeated inventory continuation")
            token = next_token
        else:
            raise ValueError("inventory pagination cap")
    if not entries:
        raise ValueError("empty successor 2025 inventory")
    result = dict(prefix=PREFIX, entries=entries, pages=pages)
    (out / "inventory.json").write_text(json.dumps(result, indent=2))
    return result


def run(frozen, history, metadata, out):
    frozen, history, metadata, out = map(pathlib.Path, (frozen, history, metadata, out))
    out.mkdir(parents=True, exist_ok=True)
    input_files = {"frozen_plan": frozen / "plan.json", "history": history, "metadata": metadata}
    for key, path in input_files.items():
        if sha256(path.read_bytes()) != INPUT_HASHES[key]:
            raise ValueError("frozen metadata identity " + key)
    prior = json.loads((frozen / "plan.json").read_text())
    if (prior["year"], len(prior["excluded_ids"]), len(prior["excluded_blocks"]), len(prior["sites"])) != (2025, 3284, 2048, 0):
        raise ValueError("V0.30 plan identity")
    expected_schedule = pd.DatetimeIndex([pd.Timestamp(year=2025, month=m, day=d, hour=h, tz="UTC")
        for m in range(1, 13) for d in (1, 8, 15, 22) for h in (0, 6, 12, 18)])
    if not pd.DatetimeIndex(pd.to_datetime(prior["schedule"], utc=True)).equals(expected_schedule):
        raise ValueError("V0.30 calendar changed")
    archive = out / "metadata"
    archive.mkdir(exist_ok=True)
    for key, path in input_files.items():
        shutil.copyfile(path, archive / (key + path.suffix))
    all_h, h, bad_h = canonical_history(pd.read_csv(history, dtype=str, keep_default_na=False))
    m, bad_m = canonical_metadata(pd.read_csv(metadata, dtype=str, keep_default_na=False))
    ids, bb = set(prior["excluded_ids"]), set(prior["excluded_blocks"])
    banned_gid = forbidden_aliases(all_h, m, ids)
    matches = geographic_matches(h, m)
    h["metadata_matches"] = [len(x) for x in matches]
    h["GHCN_ID"] = [x[0] if len(x) == 1 else "" for x in matches]
    h["matching_GHCN_IDs"] = [";".join(x) for x in matches]
    unique = h[h.metadata_matches.eq(1)].copy()
    duplicated_gid = set(unique.loc[unique.GHCN_ID.duplicated(keep=False), "GHCN_ID"])
    listing = inventory(archive / "inventory")
    entries = listing["entries"]
    h["year_file_present"] = h.GHCN_ID.isin(entries)
    h["prior_GHCN_alias"] = h.GHCN_ID.isin(banned_gid)
    h["nonunique_reverse_match"] = h.GHCN_ID.isin(duplicated_gid)
    h.to_csv(out / "crosswalk.csv", index=False)
    eligible = h[h.metadata_matches.eq(1) & h.year_file_present & ~h.prior_GHCN_alias & ~h.nonunique_reverse_match].copy()
    q = choose(eligible, ids, bb)
    q["source_key"] = q.GHCN_ID.map(lambda gid: entries[gid]["key"])
    if q.id.duplicated().any() or q.GHCN_ID.duplicated().any() or q.block.duplicated().any():
        raise ValueError("selected identifiers are not unique")
    if set(q.id) & ids or set(q.block) & bb or set(q.GHCN_ID) & banned_gid:
        raise ValueError("prior exposure leakage")
    fields = ["id", "GHCN_ID", "LAT", "LON", "ELEV(M)", "ICAO", "block", "zone", "band", "source_key"]
    plan = dict(status="fixed_2025_ghcnh_mountain_metadata_plan", year=2025,
        schedule=prior["schedule"], excluded_ids=prior["excluded_ids"], excluded_blocks=prior["excluded_blocks"],
        excluded_ghcn_ids=sorted(banned_gid), caps=CAP, source_archive="GHCNh",
        sites=q[fields].to_dict("records"), input_sha256=INPUT_HASHES,
        inventory_sha256=sha256((archive / "inventory/inventory.json").read_bytes()),
        archive_eligibility="Unique geometry crosswalk and 2025 station-year file presence; actual full-year coverage not yet evaluated",
        subsequent_gate=dict(reference_known_fraction=.7, months_at_half_known=10,
            high_elevation_m=1500, high_sites=30, high_zones=5, high_positive_sites=5, retrieval_fraction=.8))
    (out / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False))
    high = q[q.band.eq(2)]
    summary = dict(status=plan["status"], inventory_files=len(entries), inventory_pages=len(listing["pages"]),
        current_history=len(h), ambiguous_history_ids=len(bad_h), ambiguous_metadata_ids=len(bad_m),
        unique_geometry_crosswalk=int(h.metadata_matches.eq(1).sum()), nonunique_reverse_ghcn_ids=len(duplicated_gid),
        year_file_geometry_candidates=int((h.metadata_matches.eq(1) & h.year_file_present).sum()),
        excluded_ids=len(ids), excluded_blocks=len(bb), excluded_ghcn_aliases=len(banned_gid),
        pre_spatial_exclusion_candidates=len(eligible), planned=len(q), zones=int(q.zone.nunique()),
        high1500=len(high), high_zones=int(high.zone.nunique()),
        band_counts={str(k): int(v) for k, v in q.band.value_counts().items()},
        metadata_support_stages=support_stages(h, ids, bb),
        metadata_gate=bool(len(high) >= 30 and high.zone.nunique() >= 5),
        observed_coverage_evaluated=False, model_evaluation=False,
        warning="File presence is not temporal coverage. No fog outcomes or weather predictor values were used for selection. Gates and models remain frozen.")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("frozen", "history", "metadata", "out"):
        parser.add_argument("--" + key, required=True)
    run(**vars(parser.parse_args()))
