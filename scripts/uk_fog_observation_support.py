"""V0.26 audit archived weather ledgers, optionally replay matched report slots.

Public station metadata/aggregate metrics only. No biological data used.
"""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_observation_support import (validate_ledger,changes,change_bounds,decade,
    climate_pair_bounds,align_calendar,common_contrast)
from scripts.global_visibility import process

SCHEMES=(("annual","annual_climate_pairs.csv",False,24),
    ("seasonal","annual_plus_seasonality_pairs.csv",False,26),
    ("strong","annual_climate_pairs.csv",True,18))

def read(path):
    return pd.read_csv(path,dtype={"station":str})

def load(weather,historical,original,pairroot):
    w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.19 stations")
    h=read(pathlib.Path(historical)/"historical_station_year_ledger.csv")
    extra=read(pathlib.Path(weather)/"additional_station_years.csv")
    old=read(pathlib.Path(original)/"station_year_ledger.csv")
    if (len(h),len(extra),len(old))!=(456,276,512):raise ValueError("archive denominator")
    f=validate_ledger(pd.concat([h,extra,old],ignore_index=True))
    if h.station.nunique()!=76 or int(h.status.eq("supported").sum())!=411:raise ValueError("historical support")
    recent=f[f.year.ge(2021)].pivot(index="station",columns="year",values="rate").reindex(w.station)
    actual=w[["2021","2022","2023","2024"]].to_numpy(float)
    if not np.allclose(actual,recent[[2021,2022,2023,2024]].to_numpy(float),equal_nan=True,atol=1e-12,rtol=1e-10):
        raise ValueError("expanded rate replay")
    z=changes(f,h.station)
    if len(z)!=552:raise ValueError("V0.22 changes")
    pairs={}
    for name,fn,strong,n in SCHEMES:
        p=pd.read_csv(pathlib.Path(pairroot)/fn,dtype={"a":str,"b":str})
        p=p[p.study_region.eq("british_isles")&p.same_direction&p.early_nonzero].copy()
        if strong:p=p[p.early_strong].copy()
        if len(p)!=n or pd.concat([p.a,p.b]).duplicated().any():raise ValueError("V0.12 pair roster")
        pairs[name]=p
    return w,h,f,z,pairs

def fetch(job):
    s,year,expected=job
    r=dict(station=s.station,year=year,status="blocked")
    try:
        d,_=process((f"{year}/{s.station}.csv","matched_observation_calendar"),year=year)
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s.station:raise ValueError("station identity")
        for col,x,tol in (("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)):
            v=d[col].dropna()
            if not len(v) or np.max(abs(v-x))>tol:raise ValueError("station geometry")
        if d.slot.duplicated().any():raise ValueError("duplicate slot")
        a=d.set_index("slot").fog.astype(float)
        cal=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="6h",inclusive="left",tz="UTC")
        y=a.reindex(cal)
        n=int(y.notna().sum());k=int(y.eq(1).sum())
        r.update(replayed_labelled=n,replayed_positive=k)
        if n!=int(expected.labelled) or k!=int(expected.positive):
            return dict(r,reason="annual_archive_label_count_drift"),None
        return dict(r,status="supported",reason=""),align_calendar(a,year)
    except Exception as e:return dict(r,reason=repr(e)[:300]),None

def matched(w,f,z,pairs,out):
    needed={(str(r.station),int(y)) for r in z.itertuples() for y in (r.year-1,r.year)}
    for p in pairs.values():
        needed.update((str(s),y) for s in set(p.a)|set(p.b) for y in range(2021,2025))
    if len(needed)>1000:raise ValueError("fixed acquisition cap")
    positions={s.station:s for s in w.itertuples(index=False)}
    records={(r.station,int(r.year)):r for r in f.itertuples(index=False)}
    if not needed<=set(records):raise ValueError("missing supported archived key")
    print("MATCHED_PLAN "+json.dumps(dict(station_years=len(needed),stations=len({s for s,y in needed}))),flush=True)
    jobs=[(positions[s],y,records[s,y]) for s,y in sorted(needed)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        got=list(ex.map(fetch,jobs))
    ledger=pd.DataFrame([r for r,_ in got]);ledger.to_csv(out/"replay_ledger.csv",index=False)
    a={(r["station"],r["year"]):x for r,x in got if x is not None}
    rows=[]
    for r in z.itertuples(index=False):
        k=[(r.station,r.year-1),(r.station,r.year)]
        v=dict(station=r.station,year=int(r.year),archived_change=float(r.rate-r.rate_prior))
        v.update(common_contrast([a[i] for i in k],[-1,1]) if all(i in a for i in k) else dict(supported=False,contrast=None))
        rows.append(v)
    q=pd.DataFrame(rows);q.to_csv(out/"matched_annual_changes.csv",index=False)
    m=q[q.supported].copy();sign=np.sign(m.archived_change);other=np.sign(m.contrast)
    annual=dict(total=len(q),supported=len(m),archived_nonzero=int((sign!=0).sum()),
        both_nonzero=int(((sign!=0)&(other!=0)).sum()),same_sign=int(((sign==other)&(sign!=0)).sum()),
        median_abs_change_error=float(np.median(abs(m.archived_change-m.contrast))) if len(m) else None)
    result=dict(replayed_station_years=len(a),requested_station_years=len(needed),
        archive_replay_failures=ledger.loc[ledger.status.ne("supported"),"reason"].value_counts().to_dict(),
        annual_changes=annual,paired=[])
    for scheme,p in pairs.items():
        rr=[]
        for v in p.itertuples(index=False):
            # All eight station-years on exactly the same calendar cells.
            # Separate two-station, within-year support is a second estimand.
            k=[(s,y) for y in range(2021,2025) for s in (v.a,v.b)]
            r=dict(a=v.a,b=v.b,early_archived=float(v.early_difference),late_archived=float(v.late_difference),supported=False,
                early_common=None,late_common=None,all8_supported=False,early_all8=None,late_all8=None)
            if all(i in a for i in k):
                aa=[a[i] for i in k]
                years=[common_contrast(aa[2*i:2*i+2],[1,-1]) for i in range(4)]
                if all(x["supported"] for x in years):
                    r.update(supported=True,early_common=float(np.mean([x["contrast"] for x in years[:2]])),
                        late_common=float(np.mean([x["contrast"] for x in years[2:]])))
                e=common_contrast(aa,[.5,-.5,.5,-.5,0,0,0,0])
                l=common_contrast(aa,[0,0,0,0,.5,-.5,.5,-.5])
                r.update(all8_supported=e["supported"] and l["supported"],early_all8=e["contrast"],late_all8=l["contrast"],
                    all8_coverage=e["coverage"],all8_min_stratum=e["min_stratum"])
            rr.append(r)
        d=pd.DataFrame(rr);d.to_csv(out/(scheme+"_matched_pairs.csv"),index=False)
        t=d[d.supported];u=d[d.all8_supported]
        def retain(q,e,l):
            return int(((np.sign(q[e])==np.sign(q.early_archived))&(np.sign(q[l])==np.sign(q.late_archived))).sum())
        info=dict(scheme=scheme,pairs=len(d),within_year_supported=len(t),
            within_year_retained=retain(t,"early_common","late_common"),
            all8_supported=len(u),all8_retained=retain(u,"early_all8","late_all8"))
        result["paired"].append(info);print("MATCHED_PAIRS "+json.dumps(info),flush=True)
    (out/"matched_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("MATCHED_SUMMARY "+json.dumps(result,allow_nan=False),flush=True)

def run(args):
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    w,h,f,z,p=load(args.weather,args.historical,args.original,args.pairs)
    r=dict(status="observed_label_calendar_sensitivity_not_true_fog_uncertainty",
        source_runs=[49015422983,49017050538,49048072597,49060310758],
        annual_changes=change_bounds(z),by_year={str(y):change_bounds(q) for y,q in z.groupby("year")},
        decade=decade(f,h.station),
        climate_pairs={k:climate_pair_bounds(f,q) for k,q in p.items()},
        warning="Delta is an assumed maximum absolute difference between missing-slot and known-slot fog rates, not an estimated error or confidence interval. Delta=1 gives arbitrary unknown labels. Scheduled four/day report-state labels only. Matched-slot replay still conditions on both/all observations being available; missingness may depend on fog. No true exposure or ecological response inferred.")
    if r["annual_changes"]["nonzero"]!=508 or r["decade"]["stations"]!=51:
        raise ValueError("frozen V0.26 audit denominator")
    (out/"bounds_summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("OBSERVATION_BOUNDS "+json.dumps(r,allow_nan=False),flush=True)
    if args.matched:matched(w,f,z,p,out)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weather","historical","original","pairs","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--matched",action="store_true");run(p.parse_args())
