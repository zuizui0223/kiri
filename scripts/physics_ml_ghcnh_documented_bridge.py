"""V0.35: documented MW/AW/QC bridge and an existing-site 2025 coverage check.

Replay the unchanged V0.34 station panel. Preserve original response bytes and
input hashes. This checks archive migration, not prediction skill. No fitting.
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

from scripts import global_visibility as gv
from scripts.physics_ml_disjoint_reference_2017 import GEO, KEYS, read
from scripts.physics_ml_ghcnh_migration_audit import BASE, TIME, VARS, SUFFIXES
from scripts.physics_ml_ghcnh_report_bridge import WX, aliases_for, candidate, summarize
from scripts.physics_ml_ghcnh_tagged_bridge import normalize, pair, hourly_rates, aggregate, fast_collapse, COUNT_FIELDS
from scripts.physics_ml_ghcnh_documented_codes import documented_candidate, prepare_documented_fields, validate_archive_identity, INVALID_TOKEN, EXCLUDED_99
from kiri.satellite_metrics import solar_elevation

DOC_HASHES = {
    "ghcnh_DOCUMENTATION.pdf": "df5694efdc2d498f006a343165bae65701d14809174b9bed660149bd4fe591b7",
    "ghcnh-present-weather-elements.pdf": "55f9c98b473a0885a378259b563390e78308a671bbaff0ec8670f68cea1814dc",
    "ghcnh-source-list.pdf": "4f6a18c0b18825f28e72af04cc3a2ac8a26bd7015910798d1a0cee2a114f689d",
}


def hours(year):
    return pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="h", inclusive="left", tz="UTC")


def ref_summary(h, v, lon, lat, days):
    # Identical V0.27/V0.30 coverage definition without importing model packages.
    mask = (solar_elevation(h, lon, lat) <= -5) & ~h.normalize().isin(days)
    n = int(mask.sum())
    known = int(np.isfinite(v[mask]).sum())
    fg = int(np.nansum(v[mask]))
    months = sum(bool(m.any() and np.isfinite(v[m]).mean() >= .5)
                 for m in (mask & (h.month == i) for i in range(1, 13)))
    return dict(ref_n=n, ref_known=known, ref_fog=fg, ref_rate=fg / known if known else np.nan,
                ref_coverage=known / n if n else 0., ref_months=int(months),
                ref_ok=bool(n and known / n >= .7 and months >= 10))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def freeze_download(url, path):
    """Archive exactly the bytes decoded, with a hash of the uncompressed body."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(path.suffix + ".json")
    if path.exists() and sidecar.exists():
        meta = json.loads(sidecar.read_text())
        raw = gzip.decompress(path.read_bytes())
        if meta["url"] != url or meta["sha256"] != digest(raw):
            raise ValueError("frozen response identity")
        return raw, meta
    with gv.session() as s:
        response = gv.get(s, url)
    raw = response.content
    meta = dict(url=url, bytes=len(raw), sha256=digest(raw),
                etag=response.headers.get("ETag"), last_modified=response.headers.get("Last-Modified"),
                archive=path.name, representation="original_response_bytes_gzip")
    path.write_bytes(gzip.compress(raw, mtime=0))
    sidecar.write_text(json.dumps(meta, indent=2))
    return raw, meta


def parse_successor(raw, sid, gid, year):
    keep = set(TIME + GEO + ["Station_ID", "STATION", "Station_name", "Latitude", "Longitude", "Elevation"] +
               [v + s for v in VARS for s in SUFFIXES])
    d = pd.read_csv(io.BytesIO(raw), sep="|", dtype=str, keep_default_na=False,
                    usecols=lambda c: c.strip() in keep, low_memory=False)
    d.columns = d.columns.str.strip()
    d = d.rename(columns={"Latitude": "LATITUDE", "Longitude": "LONGITUDE", "Elevation": "ELEVATION"})
    if d.columns.duplicated().any() or not set(TIME + GEO + ["visibility"]) <= set(d):
        raise ValueError("successor schema")
    d["time"] = pd.to_datetime({k.lower(): pd.to_numeric(d[k], errors="coerce") for k in TIME},
                                utc=True, errors="coerce")
    validate_archive_identity(d, gid, year)
    d["ISD_STATION"] = sid
    d["GHCN_ID"] = gid
    d["archive_year"] = year
    return d


def frozen_pilot(parent, out, sid, gid, year):
    src = parent / f"pilot_{sid}_{year}.csv.gz"
    raw = src.read_bytes()
    dest = out / "raw" / src.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)
    d = pd.read_csv(io.BytesIO(raw), compression="gzip", dtype=str, keep_default_na=False, low_memory=False)
    d["time"] = pd.to_datetime(d.time, utc=True, errors="coerce")
    validate_archive_identity(d, gid, year)
    return d, dict(archive=dest.name, sha256=digest(raw), bytes=len(raw),
                   representation="V031_lossless_relevant_fields_csv_gzip", parent_artifact=16666950394,
                   source_url=f"{BASE}/hourly/access/by-year/{year}/psv/GHCNh_{gid}_{year}.psv")


def legacy_from_bytes(raw, r, source):
    """Frozen global_visibility.process rules, now operating on archived bytes.

    Exact old V0.34 annual counts and every V0.25 sparse row are replay gates.
    No modification of the historical decoder or its accepted weather codes.
    """
    sid = r["STATION"]
    d = pd.read_csv(io.BytesIO(raw), dtype=str, low_memory=False)
    if not d.STATION.eq(sid).all():
        raise ValueError("actual legacy station ID")
    d = d[d.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    d["time"] = pd.to_datetime(d.DATE, utc=True, errors="coerce")
    d = d.dropna(subset=["time"])
    d["slot"] = d.time.dt.round("h")
    d["offset_minutes"] = (d.time - d.slot).abs().dt.total_seconds() / 60
    d = d[d.offset_minutes.le(20) & d.slot.dt.year.eq(2024)].sort_values(
        ["offset_minutes", "time", "REPORT_TYPE"]).drop_duplicates(["STATION", "slot"])
    for k in GEO:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d = d[d.LATITUDE.between(-90, 90) & d.LONGITUDE.between(-180, 180)].copy()
    d["visibility_m"] = d.VIS.map(gv.visibility)
    lists = []
    for family, pattern in [("manual", r"MW[1-7]"), ("automated", r"AW[1-4]")]:
        cols = [c for c in d if re.fullmatch(pattern, c)]
        codes = [[v for v in map(gv.code, row) if v is not None]
                 for row in d[cols].itertuples(index=False, name=None)] if cols else [[] for _ in range(len(d))]
        d[family + "_weather_codes"] = [";".join(map(str, row)) for row in codes]
        lists.append(codes)
    d["fog"] = [gv.fog(v, mw, aw) for v, mw, aw in zip(d.visibility_m, *lists)]
    s = source[source.STATION.eq(sid)]
    if not len(s):
        raise ValueError("missing frozen source station")
    q = s[KEYS + ["time", "fog"] + GEO].merge(d[KEYS + ["time", "fog"] + GEO],
        on=KEYS, how="left", validate="one_to_one", suffixes=("", "_old"), indicator=True)
    if not q._merge.eq("both").all() or not q.time.eq(q.time_old).all():
        raise ValueError("source report timestamp replay")
    for k in GEO + ["fog"]:
        if not np.allclose(q[k], q[k + "_old"], atol=1e-10, rtol=0, equal_nan=True):
            raise ValueError("source report replay " + k)
    geom = ((d.LATITUDE - r["LATITUDE"]).abs().le(.001) &
            ((d.LONGITUDE - r["LONGITUDE"] + 180) % 360 - 180).abs().le(.001) &
            (d.ELEVATION - r["ELEVATION"]).abs().le(10))
    d = d[geom].copy()
    d["report_type"] = d.REPORT_TYPE.str.replace("-", "", regex=False)
    return d[solar_elevation(d.slot.dt, d.LONGITUDE, d.LATITUDE) <= -5].copy()


def policy_inventory(d, sid, year):
    adapted = prepare_documented_fields(d)
    records = []
    for v in ["visibility"] + WX:
        q = d[d[v].ne("")].copy()
        q["qc_accepted"] = adapted.loc[q.index, v + "_Quality_Code"].eq("1")
        for (sc, qc, accepted), g in q.groupby([v + "_Source_Code", v + "_Quality_Code", "qc_accepted"], dropna=False):
            records.append(dict(STATION=sid, year=year, field=v, source=str(sc), quality=str(qc),
                                qc_accepted=bool(accepted), rows=len(g)))
    return records


def coverage_2025(d, r, aliases):
    n = documented_candidate(d, r, aliases, year=2025)
    n = fast_collapse(n).sort_values(["offset", "time", "report_type"]).drop_duplicates("slot")
    h = hours(2025)
    v = n.set_index("slot").fog_candidate.reindex(h).to_numpy(float)
    days = pd.DatetimeIndex([pd.Timestamp(year=2025, month=m, day=day, tz="UTC")
                            for m in range(1, 13) for day in (1, 8, 15, 22)])
    z = ref_summary(h, v, r["LONGITUDE"], r["LATITUDE"], days)
    z.update(STATION=r["STATION"], GHCN_ID=r["GHCN_ID"], band=int(r["band"]), zone=r["zone"],
             status="ok", routine_candidate_rows=len(n), reference_year=2025)
    return z


def positive_change_reasons(old, d, r, aliases):
    """Trace newly unknown old positives; one row per old exact-time report."""
    n0 = candidate(normalize(d), r, aliases, "legacy_qc")
    j0 = pair(old, n0, "exact")
    j1 = pair(old, documented_candidate(d, r, aliases), "exact")
    if not j0[["time", "report_type"]].equals(j1[["time", "report_type"]]):
        raise ValueError("positive change key alignment")
    changed = j0[j0.tp & ~j1.new_known]
    adapted = prepare_documented_fields(d)
    rows = []
    for x in changed.itertuples():
        ix = n0.index[n0.time.eq(x.time) & n0.report_type.eq(x.report_type)]
        reasons = set()
        for k in ix:
            if adapted.loc[k, "visibility_Quality_Code"] != "1":
                reasons.add("visibility_qc:" + d.loc[k, "visibility_Source_Code"] + ":" + d.loc[k, "visibility_Quality_Code"])
            for v in WX:
                if d.loc[k, v] == "":
                    continue
                if adapted.loc[k, v + "_Quality_Code"] != "1":
                    reasons.add("weather_qc:" + d.loc[k, v + "_Source_Code"] + ":" + d.loc[k, v + "_Quality_Code"])
                if adapted.loc[k, v] in (INVALID_TOKEN, EXCLUDED_99):
                    reasons.add("weather_token:" + v + ":" + d.loc[k, v])
        rows.append(dict(STATION=r["STATION"], cohort=r["cohort"], time=x.time, report_type=x.report_type,
                         reasons=";".join(sorted(reasons)) or "other_or_duplicate"))
    return rows


def worker(r, src, meta, hist, parent, baseline, out):
    sid, gid = r["STATION"], r["GHCN_ID"]
    raw, old_meta = freeze_download(f"{gv.BASE}/2024/{sid}.csv", out / "raw" / f"isd_{sid}_2024.csv.gz")
    old = legacy_from_bytes(raw, r, src)
    if r["cohort"] == "discovery":
        d, new_meta = frozen_pilot(parent, out, sid, gid, 2024)
    else:
        url = f"{BASE}/hourly/access/by-year/2024/psv/GHCNh_{gid}_2024.psv"
        raw, new_meta = freeze_download(url, out / "raw" / f"ghcnh_{gid}_2024.psv.gz")
        d = parse_successor(raw, sid, gid, 2024)
    aliases = aliases_for(r, meta, hist)
    rows, rates, issues = [], [], []
    for variant, n in [("tagged_suffix_v034", candidate(normalize(d), r, aliases, "legacy_qc")),
                       ("documented_source_qc", documented_candidate(d, r, aliases, year=2024))]:
        for mode in ("exact", "hourly"):
            j = pair(old, n, mode)
            rec = dict(STATION=sid, cohort=r["cohort"], zone=r["zone"], band=int(r["band"]),
                       variant=variant, match_mode=mode, **summarize(j))
            if variant == "tagged_suffix_v034":
                b = baseline[baseline.STATION.eq(sid) & baseline.variant.eq("tagged_suffix") & baseline.match_mode.eq(mode)]
                if len(b) != 1 or any(int(rec[k]) != int(b.iloc[0][k]) for k in COUNT_FIELDS):
                    raise ValueError("V0.34 full report replay " + mode)
            rows.append(rec)
            bad = j.fp | j.fn | j.new_missing_old_pos
            trace = j[bad].copy()
            trace["variant"] = variant
            trace["match_mode"] = mode
            trace["cohort"] = r["cohort"]
            if len(trace):
                issues.append(trace)
        rates.append(dict(STATION=sid, cohort=r["cohort"], band=int(r["band"]), variant=variant,
                          **hourly_rates(old, n, r)))
    inventory = policy_inventory(d, sid, 2024)
    changes = positive_change_reasons(old, d, r, aliases)
    coverage = None
    provenance = [dict(STATION=sid, year=2024, family="ISD", **old_meta),
                  dict(STATION=sid, year=2024, family="GHCNh", **new_meta)]
    if r["cohort"] == "discovery":
        try:
            p, pm = frozen_pilot(parent, out, sid, gid, 2025)
            coverage = coverage_2025(p, r, aliases)
            inventory.extend(policy_inventory(p, sid, 2025))
            provenance.append(dict(STATION=sid, year=2025, family="GHCNh", **pm))
        except Exception as e:
            coverage = dict(STATION=sid, GHCN_ID=gid, band=int(r["band"]), zone=r["zone"],
                            status="failed", ref_ok=False, error=repr(e))
    return rows, rates, issues, inventory, coverage, provenance, changes


def run(parent, bridge, source, plan, previous, docs, out, workers=4):
    parent, bridge, source, plan, previous, docs, out = map(pathlib.Path,
        (parent, bridge, source, plan, previous, docs, out))
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(plan / "plan.csv", dtype={"STATION": str, "GHCN_ID": str, "zone": str, "block": str})
    b = pd.read_csv(previous / "station_comparison.csv", dtype={"STATION": str})
    prev = json.loads((previous / "summary.json").read_text())
    if len(p) != 43 or p.STATION.duplicated().any() or prev["verified"] != 41 or prev["planned"] != 43:
        raise ValueError("V0.34 panel identity")
    for name, h in DOC_HASHES.items():
        if digest((docs / name).read_bytes()) != h:
            raise ValueError("official documentation hash " + name)
    src = read(source / "source_rows.csv.gz")
    if (len(src), src.STATION.nunique()) != (16266, 425):
        raise ValueError("frozen source identity")
    meta = pd.read_csv(parent / "station_list.csv", dtype=str, keep_default_na=False)
    hist = pd.read_csv(bridge / "legacy_history.csv", dtype=str, keep_default_na=False)
    hist["id"] = hist.USAF.str.zfill(6) + hist.WBAN.str.zfill(5)
    for k in ("LAT", "LON", "ELEV(M)", "BEGIN", "END"):
        hist[k] = pd.to_numeric(hist[k], errors="coerce")
    rows, rates, issues, policies, coverage, provenance, ledger, changes = [], [], [], [], [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(worker, r, src, meta, hist, parent, b, out): r for r in p.to_dict("records")}
        for f in concurrent.futures.as_completed(futures):
            r = futures[f]
            try:
                q, a, z, inv, cov, pro, changed = f.result()
                rows.extend(q); rates.extend(a); issues.extend(z); policies.extend(inv); provenance.extend(pro)
                changes.extend(changed)
                if cov is not None:
                    coverage.append(cov)
                rec = dict(STATION=r["STATION"], cohort=r["cohort"], status="ok")
            except Exception as e:
                rec = dict(STATION=r["STATION"], cohort=r["cohort"], status="failed", error=repr(e))
            ledger.append(rec)
            print(json.dumps(rec), flush=True)
    q, a, l, c = map(pd.DataFrame, (rows, rates, ledger, coverage))
    l.to_csv(out / "ledger.csv", index=False)
    q.to_csv(out / "station_comparison.csv", index=False)
    a.to_csv(out / "hourly_rates.csv", index=False)
    c.to_csv(out / "pilot_2025_coverage.csv", index=False)
    pd.DataFrame(policies).to_csv(out / "source_quality_inventory.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "new_positive_loss_reasons.csv", index=False)
    if issues:
        pd.concat(issues, ignore_index=True).to_csv(out / "positive_losses_and_disagreements.csv.gz", index=False)
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2))
    expected = set(b.STATION)
    if set(q.STATION) != expected or not q.groupby("STATION").size().eq(4).all():
        raise ValueError("V0.34 station replay incomplete; see archived ledger")
    report = dict(status="documented_ghcnh_source_qc_bridge", planned=len(p), verified=int(l.status.eq("ok").sum()),
                  groups={}, source_qc={"343": ["0", "1", "4", "5"], "220": ["1"], "223": ["1"]},
                  documentation=DOC_HASHES, prior_run=49177896337, v034_station_count_replay=True,
                  warning="2024 decoder comparison in a reused source network; 2025 check only at the original 14 pilot sites. No independent prediction skill, model fitting, or fresh mountain validation. Source999 and AU unsupported. Missing/censored records stay unknown.")
    for keys, g in q.groupby(["cohort", "variant", "match_mode"]):
        key = ":".join(keys)
        report["groups"][key] = aggregate(g)
    for (cohort, variant), g in a.groupby(["cohort", "variant"]):
        usable = g.old_rate.notna() & g.new_rate.notna()
        dense = usable & g.old_coverage.ge(.7) & g.new_coverage.ge(.7)
        stats = {}
        for name, mask in [("common", usable), ("dense", dense)]:
            e = g.loc[mask, "new_rate"] - g.loc[mask, "old_rate"]
            stats[name] = dict(sites=len(e), bias=float(e.mean()) if len(e) else None,
                               rmse=float(np.sqrt(np.mean(e ** 2))) if len(e) else None)
        report["groups"][f"{cohort}:{variant}:annual_night_report_rate"] = stats
    good = c[c.status.eq("ok") & c.ref_ok.eq(True)]
    report["pilot_2025"] = dict(planned=14, retrieved=int(c.status.eq("ok").sum()), dense_sites=len(good),
        dense_zones=int(good.zone.nunique()), dense_high1500=int(good.band.eq(2).sum()),
        dense_positive_sites=int(good.ref_fog.gt(0).sum()),
        test="fixed >=70% reference night hours and >=10 months each >=50%; 48 sampled dates excluded",
        fresh_model_validation=False)
    report["new_positive_loss_reasons"] = {str(k): int(v) for k, v in pd.DataFrame(changes).reasons.value_counts().items()} if changes else {}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("parent", "bridge", "source", "plan", "previous", "docs", "out"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--workers", type=int, default=4)
    run(**vars(parser.parse_args()))
