"""V0.37 GHCNh dense reference for a separately declared temporal test.

Selection is fixed in the metadata plan, including failed station files. This
module does not retrieve weather predictors, fit models, or change the decoder.
Previously used spatial blocks are allowed by this temporal design; it is not
an independent geographic test. Source 999 and AU remain unsupported.
"""
import argparse
import concurrent.futures
import hashlib
import io
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd

from scripts.fresh_global_calendar import blocks, zones
from scripts.physics_ml_ghcnh_migration_audit import BASE, VARS
from scripts.physics_ml_ghcnh_report_bridge import WX, ROUTINE, EXPECTED_SOURCE, source_kind
from scripts.physics_ml_ghcnh_documented_codes import (
    documented_candidate, prepare_documented_fields, quality_accepted,
    INVALID_TOKEN, EXCLUDED_99,
)
from scripts.physics_ml_ghcnh_documented_bridge import (
    freeze_download, parse_successor, ref_summary, hours,
)
from scripts.physics_ml_ghcnh_tagged_bridge import fast_collapse
from kiri.satellite_metrics import solar_elevation

YEAR = 2025
SHARDS = 4
# All gates are fixed before any V0.37 observation values are opened. The
# high-band acquisition gate is an additional conservative denominator check.
GATES = dict(reference_known_fraction=.7, months_at_half_known=10,
             high_elevation_m=1500, high_sites=30, high_zones=5,
             high_positive_sites=5, retrieval_fraction=.8,
             primary_high_retrieval_fraction=.8)
META_FIELDS = ["STATION", "GHCN_ID", "LONGITUDE", "LATITUDE", "ELEVATION", "zone", "block", "band"]
FROZEN_INPUT_SHA256 = {
    "plan": "855edd0acf44ff789160db626d4a3eed8060a6f25b69d745cae09d97357c4e90",
    "metadata": "812ea50bd5efd1b9cc09d5800c55825b3d43b3c5aa75ab17b2848f43b1bfaaef",
    "history": "1994747ab4af1b97e63adb434b4d0d022f2daee76f0c144ea9ab46be2d906604",
}


def verified_bytes(path, key):
    """Reject changed protocol inputs before any observation request is made."""
    raw = pathlib.Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_INPUT_SHA256[key]:
        raise ValueError("frozen input hash mismatch: " + key)
    return raw


def validate_declared_gates(declared):
    if declared != GATES:
        raise ValueError("missing or changed temporal gate declaration")


def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR, month=m, day=d, hour=h, tz="UTC")
        for m in range(1, 13) for d in (1, 8, 15, 22) for h in (0, 6, 12, 18)])


def read_plan(root):
    root = pathlib.Path(root)
    p = json.loads(verified_bytes(root / "plan.json", "plan"))
    if p["year"] != YEAR or not pd.DatetimeIndex(pd.to_datetime(p["schedule"], utc=True)).equals(schedule()):
        raise ValueError("wrong frozen temporal year/calendar")
    validate_declared_gates(p.get("subsequent_gate"))
    d = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
                                               "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    if not set(META_FIELDS + ["source_key"]) <= set(d):
        raise ValueError("temporal plan schema")
    d["STATION"] = d.STATION.astype(str)
    d["GHCN_ID"] = d.GHCN_ID.astype(str)
    if d.empty or any(d[k].duplicated().any() for k in ("STATION", "GHCN_ID", "block")):
        raise ValueError("empty or duplicate temporal plan")
    if not d.STATION.str.fullmatch(r"\d{11}").all() or not d.GHCN_ID.str.fullmatch(r"[A-Za-z0-9]{11}").all():
        raise ValueError("temporal plan station identifiers")
    xyz = d[["LONGITUDE", "LATITUDE", "ELEVATION"]].to_numpy(float)
    if not np.isfinite(xyz).all() or not d.LONGITUDE.between(-180, 180).all() or not d.LATITUDE.between(-90, 90).all():
        raise ValueError("temporal plan coordinates")
    if not pd.Series(blocks(d.LONGITUDE, d.LATITUDE), index=d.index).eq(d.block).all():
        raise ValueError("temporal plan blocks")
    if not pd.Series(zones(d.LONGITUDE, d.LATITUDE), index=d.index).eq(d.zone).all():
        raise ValueError("temporal plan zones")
    band = np.select([d.ELEVATION.ge(1500), d.ELEVATION.ge(500)], [2, 1], default=0)
    if not d.band.eq(band).all():
        raise ValueError("temporal plan altitude bands")
    keys = d.GHCN_ID.map(lambda gid: f"hourly/access/by-year/{YEAR}/psv/GHCNh_{gid}_{YEAR}.psv")
    if not d.source_key.eq(keys).all():
        raise ValueError("temporal station-year source key")
    return p, d


def query_frame(p):
    """Label-free fixed schedule, identical night definition to V0.30."""
    d = pd.DataFrame(p["sites"]).rename(columns={"id": "STATION", "LON": "LONGITUDE",
                                               "LAT": "LATITUDE", "ELEV(M)": "ELEVATION"})
    d["STATION"] = d.STATION.astype(str)
    q = d[["STATION", "LONGITUDE", "LATITUDE", "ELEVATION", "block", "zone", "band"]].merge(
        pd.DataFrame({"slot": schedule()}), how="cross")
    q = q[solar_elevation(q.slot.dt, q.LONGITUDE, q.LATITUDE) <= -5].copy()
    q["nominal_illumination"] = "night"
    q["day"] = q.slot.dt.strftime("%Y-%m-%d")
    q["fog"] = np.nan
    if q.duplicated(["STATION", "slot"]).any():
        raise ValueError("duplicate temporal query slot")
    return q.reset_index(drop=True)


def metadata_inputs(root):
    root = pathlib.Path(root)
    meta_path = root / "metadata" / "station_list.csv"
    hist_path = root / "metadata" / "legacy_history.csv"
    input_paths = {"plan": root / "plan.json", "metadata": meta_path, "history": hist_path}
    raw = {key: verified_bytes(path, key) for key, path in input_paths.items()}
    meta = pd.read_csv(io.BytesIO(raw["metadata"]), dtype=str, keep_default_na=False)
    hist = pd.read_csv(io.BytesIO(raw["history"]), dtype=str, keep_default_na=False)
    hist["id"] = hist.USAF.str.zfill(6) + hist.WBAN.str.zfill(5)
    for k in ("LAT", "LON", "ELEV(M)", "BEGIN", "END"):
        hist[k] = pd.to_numeric(hist[k], errors="coerce")
    manifest = {key: hashlib.sha256(value).hexdigest() for key, value in raw.items()}
    return meta, hist, manifest


def aliases_for_year(r, meta, history, year=YEAR):
    """V0.32 identity rules, with explicit requested-year history overlap.

    Historical END need only overlap the requested year: ISD terminated during
    2025. Actual successor coverage, coordinates and source IDs are checked
    separately. No alias permits a previously unsupported source or QC code.
    """
    m = meta[meta.GHCN_ID.eq(r["GHCN_ID"])]
    if len(m) != 1:
        return {}
    z = m.iloc[0]
    xyz = pd.to_numeric(z[["LONGITUDE", "LATITUDE", "ELEVATION"]], errors="coerce")
    if not (abs(xyz.LATITUDE - r["LATITUDE"]) <= .001 and
            abs((xyz.LONGITUDE - r["LONGITUDE"] + 180) % 360 - 180) <= .001 and
            abs(xyz.ELEVATION - r["ELEVATION"]) <= 10):
        return {}
    old = history[history.id.eq(r["STATION"])].copy()
    old = old[(old.LAT - r["LATITUDE"]).abs().le(.001) &
              ((old.LON - r["LONGITUDE"] + 180) % 360 - 180).abs().le(.001) &
              (old["ELEV(M)"] - r["ELEVATION"]).abs().le(10) &
              old.BEGIN.le(year * 10000 + 1231) & old.END.ge(year * 10000 + 101)]
    if old.empty:
        return {}
    answer = {}
    wmo = str(z.WMO_ID).strip()
    if re.fullmatch(r"\d{5}", wmo) and r["STATION"][:6] == wmo + "0" and meta.WMO_ID.eq(wmo).sum() == 1:
        answer["WMO-" + wmo] = "WMO"
    icao = str(z.ICAO).strip().upper()
    if (re.fullmatch(r"[A-Z][A-Z0-9]{3}", icao) and meta.ICAO.eq(icao).sum() == 1 and
            set(old.ICAO.dropna()) == {icao}):
        answer["ICAO-" + icao] = "ICAO"
    return answer


def frequency_bounds(n, known, fog):
    """Bounds under unrestricted binary outcomes in all unknown nominal hours."""
    if not (0 <= fog <= known <= n):
        raise ValueError("invalid frequency denominator")
    return (fog / n, (fog + n - known) / n) if n else (np.nan, np.nan)


def record_diagnostics(d, r, aliases):
    """First-block raw-record reasons plus source/QC/token inventory.

    These raw-record counts are not nominal-hour losses. The hourly archive
    separately identifies unknown slots and duplicate conflicts. AU inventory
    is retained without assigning AU QC acceptance or translating its codes.
    """
    prepared = prepare_documented_fields(d)
    reason = pd.Series("candidate_record", index=d.index, dtype=object)
    def mark(mask, label):
        reason.loc[reason.eq("candidate_record") & mask] = label
    xyz = d[["LONGITUDE", "LATITUDE", "ELEVATION"]].apply(pd.to_numeric, errors="coerce")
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
    for v in WX:
        present = prepared[v].ne("")
        same = (d[v + "_Source_Station_ID"].eq(d.visibility_Source_Station_ID) &
                d[v + "_Source_Code"].eq(d.visibility_Source_Code) &
                d[v + "_Report_Type"].eq(d.visibility_Report_Type))
        mark(present & ~same, "weather_provenance_conflict")
        mark(present & prepared[v + "_Quality_Code"].ne("1"), "weather_quality")
        mark(prepared[v].eq(INVALID_TOKEN), "undocumented_weather_token")
        mark(prepared[v].eq(EXCLUDED_99), "legacy_weather_code99")
    inventory = []
    for v in ["visibility"] + WX + [x for x in VARS if "_AU" in x and x in d]:
        for suffix in ("_Source_Code", "_Quality_Code"):
            if v + suffix not in d:
                raise ValueError("missing source inventory field " + v + suffix)
        q = d.loc[d[v].ne(""), [v, v + "_Source_Code", v + "_Quality_Code"]].copy()
        is_au = "_AU" in v
        for (source, qc), g in q.groupby([v + "_Source_Code", v + "_Quality_Code"], dropna=False):
            inventory.append(dict(STATION=r["STATION"], field=v, source=str(source), quality=str(qc),
                rows=len(g), family_supported=not is_au,
                qc_accepted=None if is_au else quality_accepted(source, qc)))
    token_rows = []
    for v in WX:
        q = pd.DataFrame({"raw_token": d[v], "adapted": prepared[v]})
        q = q[q.raw_token.ne("")]
        for (raw, adapted), g in q.groupby(["raw_token", "adapted"], dropna=False):
            token_rows.append(dict(STATION=r["STATION"], field=v, raw_token=raw,
                                   adapted_token=adapted, rows=len(g)))
    return reason, inventory, token_rows


def station_reference(r, d, queries, aliases):
    n = documented_candidate(d, r, aliases, year=YEAR)
    reasons, source_counts, tokens = record_diagnostics(d, r, aliases)
    n["unknown_reason"] = reasons.loc[n.index]
    n.loc[n.fog_candidate.notna(), "unknown_reason"] = "known"
    n.loc[n.fog_candidate.isna() & n.unknown_reason.eq("candidate_record"), "unknown_reason"] = "fog_definition_unknown"
    reasons.loc[n.index] = n.unknown_reason
    n = fast_collapse(n).sort_values(["offset", "time", "report_type"]).drop_duplicates("slot")
    n.loc[n.duplicate_conflict.eq(True), "unknown_reason"] = "duplicate_conflict"
    if n.slot.duplicated().any():
        raise ValueError("duplicate decoded nominal hour")
    h = hours(YEAR)
    all_hours = n.set_index("slot").reindex(h)
    all_hours.index.name = "slot"
    all_hours["STATION"] = r["STATION"]
    all_hours["GHCN_ID"] = r["GHCN_ID"]
    all_hours["unknown_reason"] = all_hours.unknown_reason.fillna("no_supported_routine_report")
    v = all_hours.fog_candidate.to_numpy(float)
    days = schedule().normalize().unique()
    night = solar_elevation(h, r["LONGITUDE"], r["LATITUDE"]) <= -5
    all_hours["night"] = night
    all_hours["reference"] = night & ~h.normalize().isin(days)
    all_hours["sampled"] = h.isin(queries.slot)
    idx = h.get_indexer(queries.slot)
    if (idx < 0).any() or not all_hours.loc[queries.slot, "night"].all():
        raise ValueError("sample calendar identity")
    observed = v[idx]
    sample_known = int(np.isfinite(observed).sum())
    sample_fog = int(np.nansum(observed))
    metrics = dict(**{k: r[k] for k in META_FIELDS}, status="ok", downloaded=True,
        sample_n=len(idx), sample_known=sample_known, sample_fog=sample_fog,
        sample_rate=sample_fog / sample_known if sample_known else np.nan,
        **ref_summary(h, v, r["LONGITUDE"], r["LATITUDE"], days))
    metrics["ref_lower"], metrics["ref_upper"] = frequency_bounds(metrics["ref_n"], metrics["ref_known"], metrics["ref_fog"])
    metrics["sample_lower"], metrics["sample_upper"] = frequency_bounds(len(idx), sample_known, sample_fog)
    metrics.update(raw_records=len(d), decoded_hourly_records=len(n),
                   raw_source999_visibility=int(d.visibility_Source_Code.eq("999").sum()),
                   raw_au_present=int(d[[v for v in VARS if "_AU" in v and v in d]].ne("").any(axis=1).sum()))
    reason_rows = []
    for month in range(1, 13):
        for reason, count in reasons[d.time.dt.month.eq(month)].value_counts().items():
            reason_rows.append(dict(STATION=r["STATION"], scope="raw_records", month=month,
                                    reason=reason, count=int(count)))
        q = all_hours[all_hours.reference & (all_hours.index.month == month)]
        for reason, count in q.unknown_reason.value_counts().items():
            reason_rows.append(dict(STATION=r["STATION"], scope="reference_hours", month=month,
                                    reason=reason, count=int(count)))
    all_hours = all_hours.rename(columns={"fog_candidate": "fog"}).reset_index()
    return metrics, all_hours, source_counts, tokens, reason_rows


def failed_station(r, queries, error, downloaded=False):
    h = hours(YEAR)
    z = dict(**{k: r[k] for k in META_FIELDS}, status="failed", downloaded=bool(downloaded), error=repr(error),
        sample_n=len(queries), sample_known=0, sample_fog=0, sample_rate=np.nan,
        sample_lower=0. if len(queries) else np.nan, sample_upper=1. if len(queries) else np.nan,
        **ref_summary(h, np.full(len(h), np.nan), r["LONGITUDE"], r["LATITUDE"], schedule().normalize().unique()))
    z["ref_lower"], z["ref_upper"] = frequency_bounds(z["ref_n"], 0, 0)
    return z


def worker(r, queries, meta, history, out):
    provenance = dict(STATION=r["STATION"], GHCN_ID=r["GHCN_ID"], year=YEAR,
                      aliases={}, status="failed", downloaded=False)
    try:
        aliases = aliases_for_year(r, meta, history)
        provenance["aliases"] = aliases
        raw, archived = freeze_download(BASE + "/" + r["source_key"],
            out / "raw" / f"GHCNh_{r['GHCN_ID']}_{YEAR}.psv.gz")
        provenance.update(archived, downloaded=True)
        d = parse_successor(raw, r["STATION"], r["GHCN_ID"], YEAR)
        result = station_reference(r, d, queries, aliases)
        metrics, decoded, sources, tokens, reasons = result
        target = out / "decoded"
        target.mkdir(parents=True, exist_ok=True)
        decoded.to_csv(target / f"{r['STATION']}_{YEAR}.csv.gz", index=False)
        provenance["status"] = "ok"
        return metrics, sources, tokens, reasons, provenance
    except Exception as error:
        provenance["error"] = repr(error)
        return failed_station(r, queries, error, provenance["downloaded"]), [], [], [], provenance


def acquire(root, shard, out, workers=4):
    root, out = pathlib.Path(root), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p, plan = read_plan(root)
    meta, history, manifest = metadata_inputs(root)
    manifest.update(year=YEAR, shard=shard, shards=SHARDS, gates=GATES)
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    q = query_frame(p)
    by_station = {sid: rows for sid, rows in q.groupby("STATION")}
    selected = plan.sort_values("STATION").iloc[shard::SHARDS]
    rows, sources, tokens, reasons, provenance = [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, r, by_station.get(r["STATION"], q.iloc[:0]), meta, history, out): r
                   for r in selected.to_dict("records")}
        for future in concurrent.futures.as_completed(futures):
            r, s, t, reason, pro = future.result()
            rows.append(r); sources.extend(s); tokens.extend(t); reasons.extend(reason); provenance.append(pro)
            print(json.dumps({k: r[k] for k in ("STATION", "status", "ref_ok", "ref_known", "ref_n", "ref_months")}), flush=True)
    d = pd.DataFrame(rows)
    if len(d) != len(selected) or d.STATION.duplicated().any():
        raise ValueError("temporal acquisition denominator")
    d.to_csv(out / "reference_sites.csv.gz", index=False)
    d[[k for k in META_FIELDS + ["status", "downloaded", "error"] if k in d]].to_csv(out / "ledger.csv", index=False)
    pd.DataFrame(sources).to_csv(out / "source_quality_inventory.csv", index=False)
    pd.DataFrame(tokens).to_csv(out / "weather_token_inventory.csv", index=False)
    pd.DataFrame(reasons).to_csv(out / "unknown_reason_counts.csv", index=False)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(dict(shard=shard, planned=len(d), retrieved=int(d.status.eq("ok").sum()),
                          dense=int(d.ref_ok.eq(True).sum()))), flush=True)


def support_report(reference, plan):
    d = reference.copy()
    if d.STATION.duplicated().any() or set(d.STATION) != set(plan.STATION):
        raise ValueError("reference acquisition denominator differs from plan")
    paired = d.merge(plan[META_FIELDS], on="STATION", validate="one_to_one", suffixes=("", "_plan"))
    for k in META_FIELDS[1:]:
        same = (np.allclose(paired[k], paired[k + "_plan"], rtol=0, atol=1e-10)
                if k in ("LONGITUDE", "LATITUDE", "ELEVATION")
                else paired[k].eq(paired[k + "_plan"]).all())
        if not same:
            raise ValueError("reference metadata differs from plan: " + k)
    for prefix in ("ref", "sample"):
        for row in d[[prefix + "_n", prefix + "_known", prefix + "_fog"]].itertuples(index=False, name=None):
            frequency_bounds(*row)
    valid = d.ref_n.gt(0) & d.ref_known.div(d.ref_n).ge(.7) & d.ref_months.ge(10)
    if not d.ref_ok.eq(valid).all() or (d.status.ne("ok") & valid).any():
        raise ValueError("reference coverage gate inconsistent with denominator")
    if not d.status.isin(["ok", "failed"]).all():
        raise ValueError("unknown acquisition status")
    a = d[d.status.eq("ok") & valid]
    high = a[a.band.eq(2)]
    planned_high = d[d.band.eq(2)]
    retrieved = int(d.status.eq("ok").sum())
    retrieved_high = int(planned_high.status.eq("ok").sum())
    overall_fraction = retrieved / len(d) if len(d) else 0.
    high_fraction = retrieved_high / len(planned_high) if len(planned_high) else 0.
    checks = dict(overall_retrieval=overall_fraction >= .8,
        high_retrieval=high_fraction >= .8, high_sites=len(high) >= 30,
        high_zones=high.zone.nunique() >= 5, high_positive_sites=high.ref_fog.gt(0).sum() >= 5)
    checks = {k: bool(v) for k, v in checks.items()}
    return dict(status="temporal_2025_ghcnh_reference_support", year=YEAR,
        planned=len(d), retrieved=retrieved, downloaded=int(d.downloaded.eq(True).sum()),
        retrieval_fraction=overall_fraction, planned_high1500=len(planned_high), retrieved_high1500=retrieved_high,
        high_retrieval_fraction=high_fraction, dense=len(a), dense_zones=int(a.zone.nunique()),
        dense_high1500=len(high), high_zones=int(high.zone.nunique()), high_positive=int(high.ref_fog.gt(0).sum()),
        gate=all(checks.values()), checks=checks, gates=GATES,
        band_counts={str(k): int(v) for k, v in a.band.value_counts().items()},
        warning="Temporally new 2025 observations in previously exposed spatial blocks, excluding the earlier 2025 pilot. Not independent geographic validation. No weather predictors or model fitting. Bounds allow unrestricted binary labels at unknown hours; not physical-fog confidence intervals.")


def reference_gate(root, refs, out):
    root, refs, out = pathlib.Path(root), pathlib.Path(refs), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p, plan = read_plan(root)
    _, _, manifest = metadata_inputs(root)
    paths = sorted(refs.rglob("reference_sites.csv.gz"))
    if len(paths) != SHARDS:
        raise ValueError("four reference shards required")
    rows, indices = [], []
    for path in paths:
        shard_manifest = json.loads((path.parent / "input_manifest.json").read_text())
        if any(shard_manifest[k] != manifest[k] for k in manifest) or shard_manifest["gates"] != GATES:
            raise ValueError("reference input provenance differs from plan")
        shard = shard_manifest["shard"]
        indices.append(shard)
        d = pd.read_csv(path, dtype={"STATION": str, "GHCN_ID": str, "zone": str, "block": str})
        expected = set(plan.sort_values("STATION").iloc[shard::SHARDS].STATION)
        if set(d.STATION) != expected or d.STATION.duplicated().any():
            raise ValueError("reference shard station denominator")
        rows.append(d)
    if sorted(indices) != list(range(SHARDS)):
        raise ValueError("duplicate or missing reference shard")
    d = pd.concat(rows, ignore_index=True).sort_values("STATION")
    report = support_report(d, plan)
    d.to_csv(out / "reference_sites.csv.gz", index=False)
    query_frame(p).to_csv(out / "queries.csv.gz", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "input_manifest.json").write_text(json.dumps(dict(**manifest, gates=GATES), indent=2))
    print(json.dumps(report, allow_nan=False), flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("proceed=" + str(report["gate"]).lower() + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("acquire")
    a.add_argument("--root", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    a.add_argument("--workers", type=int, default=4)
    a = sub.add_parser("reference_gate")
    for key in ("root", "refs", "out"):
        a.add_argument("--" + key, required=True)
    args = vars(parser.parse_args())
    mode = args.pop("mode")
    globals()[mode](**args)
