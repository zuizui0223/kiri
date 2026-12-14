"""Diagnostic-only monthly replay of the frozen V0.37 reference archive.

No acquisition, model prediction, gate modification, or temporal workflow hook.
The eligible/ineligible split is descriptive: it uses full-year coverage.
"""
import argparse
import hashlib
import io
import json
import pathlib

import pandas as pd


def aggregate(s):
    values = s.loc[s.ref_n.gt(0), "coverage"]
    return dict(sites=len(s), sites_with_reference_hours=int(s.ref_n.gt(0).sum()),
        ref_n=int(s.ref_n.sum()), ref_known=int(s.ref_known.sum()), ref_fog=int(s.ref_fog.sum()),
        coverage=float(s.ref_known.sum() / s.ref_n.sum()) if s.ref_n.sum() else None,
        median_site_coverage=float(values.median()) if len(values) else None,
        q25_site_coverage=float(values.quantile(.25)) if len(values) else None,
        q75_site_coverage=float(values.quantile(.75)) if len(values) else None,
        sites_ge_half=int(values.ge(.5).sum()), sites_ge_70pct=int(values.ge(.7).sum()),
        sites_zero_known=int((s.ref_n.gt(0) & s.ref_known.eq(0)).sum()),
        sites_positive=int(s.ref_fog.gt(0).sum()))


def run(refs, shards, out):
    refs, shards, out = map(pathlib.Path, (refs, shards, out))
    raw_reference = (refs / "reference_sites.csv.gz").read_bytes()
    r = pd.read_csv(io.BytesIO(raw_reference), compression="gzip",
                    dtype={"STATION": str, "GHCN_ID": str, "zone": str, "block": str})
    r = r.set_index("STATION", drop=False)
    if (not r.index.is_unique or
            (len(r), int(r.band.eq(2).sum()), int((r.band.eq(2) & r.ref_ok.eq(True)).sum())) !=
            (501, 180, 29)):
        raise ValueError("frozen V0.37 reference identity")
    calendar = pd.date_range("2025-01-01", "2026-01-01", freq="h", inclusive="left", tz="UTC")
    paths = sorted(shards.rglob("decoded/*.csv.gz"))
    if len(paths) != len(r):
        raise ValueError("decoded acquisition denominator")
    monthly, manifest, ranges = [], [], []
    seen = set()
    for path in paths:
        raw = path.read_bytes()
        d = pd.read_csv(io.BytesIO(raw), compression="gzip", dtype={"STATION": str},
                        usecols=["slot", "STATION", "fog", "reference", "night", "sampled"])
        d["slot"] = pd.to_datetime(d.slot, utc=True)
        ids = d.STATION.unique()
        if len(ids) != 1 or ids[0] not in r.index or ids[0] in seen:
            raise ValueError("decoded station identity")
        sid = ids[0]
        seen.add(sid)
        a = r.loc[sid]
        if not pd.DatetimeIndex(d.slot).equals(calendar):
            raise ValueError("decoded annual hour lattice: " + sid)
        if (not d.fog.dropna().isin([0., 1.]).all() or
                (d.reference & ~d.night).any() or (d.reference & d.sampled).any()):
            raise ValueError("decoded labels/reference scope: " + sid)
        z = d[d.reference].copy()
        z["month"] = z.slot.dt.month
        z["known"] = z.fog.notna()
        m = z.groupby("month").agg(ref_n=("slot", "size"), ref_known=("known", "sum"),
                                    ref_fog=("fog", "sum")).reindex(range(1, 13), fill_value=0)
        m["ref_fog"] = m.ref_fog.astype(int)
        m["coverage"] = m.ref_known.div(m.ref_n.where(m.ref_n.gt(0)))
        replay = tuple(m[["ref_n", "ref_known", "ref_fog"]].sum().astype(int))
        expected = tuple(int(a[k]) for k in ("ref_n", "ref_known", "ref_fog"))
        eligible = bool(m.ref_known.sum() / m.ref_n.sum() >= .7 and m.coverage.ge(.5).sum() >= 10)
        if replay != expected or int(m.coverage.ge(.5).sum()) != a.ref_months or eligible != a.ref_ok:
            raise ValueError("monthly replay differs from frozen reference: " + sid)
        monthly.append(m.reset_index().assign(STATION=sid, band=int(a.band),
            ELEVATION=float(a.ELEVATION), zone=a.zone, ref_ok=bool(a.ref_ok)))
        known = z[z.known]
        ranges.append(dict(STATION=sid,
            first_known=known.slot.min().isoformat() if len(known) else None,
            last_known=known.slot.max().isoformat() if len(known) else None))
        manifest.append(dict(path=str(path.relative_to(shards)),
            sha256=hashlib.sha256(raw).hexdigest(), compressed_bytes=len(raw)))
    if seen != set(r.index):
        raise ValueError("missing decoded station")
    m = pd.concat(monthly, ignore_index=True)
    rr = pd.DataFrame(ranges).merge(r.reset_index(drop=True)[[
        "STATION", "band", "ref_ok", "ref_n", "ref_known", "ref_coverage", "ref_months"]],
        on="STATION", validate="one_to_one")
    groups = dict(all=set(r.index), low500=set(r[r.band.eq(0)].index),
        mid500=set(r[r.band.eq(1)].index), high1500=set(r[r.band.eq(2)].index),
        high1500_ref_eligible=set(r[r.band.eq(2) & r.ref_ok.eq(True)].index),
        high1500_ref_ineligible=set(r[r.band.eq(2) & ~r.ref_ok.eq(True)].index))
    ag = pd.DataFrame([dict(group=name, month=int(month), **aggregate(s))
        for name, ids in groups.items()
        for month, s in m[m.STATION.isin(ids)].groupby("month")])
    q = m.assign(quarter=(m.month - 1) // 3 + 1).groupby(
        ["STATION", "quarter"], as_index=False)[["ref_n", "ref_known", "ref_fog"]].sum()
    q["coverage"] = q.ref_known.div(q.ref_n.where(q.ref_n.gt(0)))
    quarterly, annual = [], {}
    for name, ids in groups.items():
        for quarter, s in q[q.STATION.isin(ids)].groupby("quarter"):
            quarterly.append(dict(group=name, quarter=int(quarter), **aggregate(s)))
        s = r[r.index.isin(ids)].copy()
        annual_pass, month_pass = s.ref_coverage.ge(.7), s.ref_months.ge(10)
        qp = q[q.STATION.isin(ids)].pivot(index="STATION", columns="quarter", values="coverage")
        pair = (qp[4] - qp[1]).dropna()
        a = dict(sites=len(s), zones=int(s.zone.nunique()), ref_eligible=int(s.ref_ok.eq(True).sum()),
            reference_hours=int(s.ref_n.sum()), known_hours=int(s.ref_known.sum()),
            positive_hours=int(s.ref_fog.sum()),
            weighted_known_fraction=float(s.ref_known.sum() / s.ref_n.sum()),
            median_site_known_fraction=float(s.ref_coverage.median()),
            positive_sites=int(s.ref_fog.gt(0).sum()), no_known_reference_hours=int(s.ref_known.eq(0).sum()),
            monthly_half_known_count_distribution={str(int(k)): int(v)
                for k, v in s.ref_months.value_counts().sort_index().items()},
            gate_cross_counts=dict(pass_both=int((annual_pass & month_pass).sum()),
                annual_only=int((annual_pass & ~month_pass).sum()),
                month_count_only=int((~annual_pass & month_pass).sum()),
                fail_both=int((~annual_pass & ~month_pass).sum())),
            q4_minus_q1=dict(paired_sites=len(pair), median_percentage_points=float(pair.median() * 100),
                q25_percentage_points=float(pair.quantile(.25) * 100),
                q75_percentage_points=float(pair.quantile(.75) * 100),
                decreased_at_least_10pp=int(pair.le(-.1).sum()),
                increased_at_least_10pp=int(pair.ge(.1).sum()),
                q1_ge_half_q4_lt_half=int((qp[1].ge(.5) & qp[4].lt(.5)).sum()),
                q1_lt_half_q4_ge_half=int((qp[1].lt(.5) & qp[4].ge(.5)).sum())))
        periods = rr[rr.STATION.isin(ids)]
        for key in ("first_known", "last_known"):
            dates = pd.to_datetime(periods[key], utc=True)
            a[key + "_month_counts"] = {str(int(k)): int(v)
                for k, v in dates.dt.month.value_counts().sort_index().items()}
        annual[name] = a
    report = dict(status="diagnostic_only_existing_2025_reference",
        reference_csv_sha256=hashlib.sha256(raw_reference).hexdigest(), decoded_files=len(paths),
        decoded_rows=len(paths) * len(calendar), all_site_month_counts_replay_reference_csv=True,
        gates_unchanged=True, model_predictions_run=False,
        reference_scope="Frozen night reference hours outside the 48 sampled dates. Known means a binary fog endpoint was decoded under the frozen documented source/QC rules; it does not mean any report exists or physical fog truth is known.",
        coverage_definition="Coverage is sum(known reference hours)/sum(reference hours); site quantiles omit months with zero reference-hour denominator. Such zero denominators remain zero in totals.",
        period_change_caution="Descriptive period comparisons do not identify causes such as archive absence, source changes, QC rejection or weather-code ambiguity. Night-hour denominators vary seasonally. Eligible/ineligible groups are defined by full-year coverage, so their contrast is descriptive, not an independent test. The 10-percentage-point change counts are descriptive summaries, not new eligibility gates.",
        groups=annual)
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "site_monthly_reference_coverage.csv.gz", index=False)
    rr.to_csv(out / "site_reference_periods.csv", index=False)
    ag.to_csv(out / "monthly_reference_coverage.csv", index=False)
    pd.DataFrame(quarterly).to_csv(out / "quarterly_reference_coverage.csv", index=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "decoded_input_hashes.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(dict(status=report["status"], decoded_files=len(paths),
        decoded_rows=report["decoded_rows"], groups={name: {key: value[key] for key in
        ("sites", "ref_eligible", "weighted_known_fraction", "gate_cross_counts")}
        for name, value in annual.items()}), allow_nan=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("refs", "shards", "out"):
        parser.add_argument("--" + key, required=True)
    run(**vars(parser.parse_args()))
