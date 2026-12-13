"""V0.40 adult-flight calendar weather audit; ECN metadata readiness."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_observation_support import validate_ledger
from kiri.fog_hourly_ecology import phase_summary
from kiri.fog_moth_flight import FLIGHT,WINDOWS,summarize,representative_support
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_fog_hourly_ecology import fetch

def run(original,weather,pairs,joint,historical,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    read=lambda p:pd.read_csv(p,dtype={"station":str,"a":str,"b":str,"high":str,"low":str})
    w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
    o=read(pathlib.Path(original)/"stations.csv")
    if len(w)!=237 or len(o)!=128 or w.station.duplicated().any():raise ValueError("station roster")
    f=validate_ledger(pd.concat([read(pathlib.Path(original)/"station_year_ledger.csv"),
        read(pathlib.Path(weather)/"additional_station_years.csv")],ignore_index=True))
    hist=read(pathlib.Path(historical)/"historical_station_year_ledger.csv")
    if len(hist)!=456 or len(validate_ledger(hist))!=411:raise ValueError("historical replay")
    sites=pd.read_csv("data_sources/ecn_representative_sites.csv")
    e=representative_support(sites,w,hist)
    e.to_csv(out/"ecn_representative_support.csv",index=False)
    ec=[dict(radius_km=r,representative_sites=int(e.distance_km.le(r).sum()),
        with_archived_2015=int((e.distance_km.le(r)&e.weather_2015).sum())) for r in (5,10,20)]
    if [(x["representative_sites"],x["with_archived_2015"]) for x in ec]!=[(2,0),(5,1),(10,4)]:
        raise ValueError("ECN metadata result replay")
    print("ECN_METADATA "+json.dumps(ec,allow_nan=False),flush=True)
    p=read(pathlib.Path(pairs)/"annual_climate_pairs.csv")
    p=p[p.study_region.eq("british_isles")].copy()
    # Acquire the same frozen 224 weather keys as V0.38 and replay them,
    # but do not test the joint butterfly geography for moth phenology.
    all_plans={"annual":oriented_pairs(p),"strong":oriented_pairs(p,True),
        "joint":oriented_pairs(read(pathlib.Path(joint)/"seasonal_stable_weather_weather_pairs.csv"))}
    if [len(v) for v in all_plans.values()]!=[24,18,6]:raise ValueError("pair roster")
    ids=set().union(*(set(q.high)|set(q.low) for q in all_plans.values()))
    keys={(s,y) for s in ids for y in range(2021,2025)}
    if len(keys)!=224:raise ValueError("V0.38 planned support")
    records={(r.station,int(r.year)):r for r in f.itertuples(index=False)}
    pos={r.station:r for r in w.itertuples(index=False)}
    old=read(pathlib.Path(prior)/"hourly_pair_regimes.csv")
    oldledger=read(pathlib.Path(prior)/"weather_replay_ledger.csv")
    if len(old)!=48*6 or len(oldledger)!=224 or oldledger.duplicated(["station","year"]).any():
        raise ValueError("V0.38 source ledger")
    lookup=oldledger.set_index(["station","year"])
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        got=list(ex.map(fetch,[(pos[s],y,records[s,y]) for s,y in sorted(keys)]))
    pd.DataFrame([r for r,_ in got]).to_csv(out/"weather_replay_ledger.csv",index=False)
    data={}
    for r,v in got:
        if v is None:continue
        k=(r["station"],r["year"])
        t=lookup.loc[k]
        for c in ("hourly_known","hourly_positive","replayed_labelled","replayed_positive"):
            if r[c]!=t[c]:raise ValueError("V0.38 hourly count drift")
        data[k]=v
    rows=[];n_replay=0
    for scheme,q in all_plans.items():
        for i,r in enumerate(q.itertuples(index=False)):
            k=[(s,y) for y in range(2021,2025) for s in (r.high,r.low)]
            if all(x in data for x in k):
                arrays=[(data[k[j]][0],data[k[j+1]][0],data[k[j]][1],data[k[j+1]][1]) for j in range(0,8,2)]
                archived=old[old.scheme.eq(scheme)&old.a.eq(r.a)&old.b.eq(r.b)].set_index("window")
                for v in phase_summary(arrays,pos[r.high],pos[r.low]):
                    t=archived.loc[v["window"]]
                    for c in ("supported","years_supported","synchronous","high_positive","low_positive"):
                        if v[c]!=t[c]:raise ValueError("V0.38 regime replay "+c)
                    if v["supported"] and not np.allclose([v["early"],v["late"]],[t.early,t.late],atol=1e-12,rtol=1e-9):
                        raise ValueError("V0.38 effect replay")
                    n_replay+=1
                if scheme=="joint":continue
                rr=summarize(arrays,pos[r.high],pos[r.low])
            else:
                if scheme=="joint":continue
                rr=[dict(window=k,supported=False,early=None,late=None,retained=False,reversed_both=False,
                    any_reversal=False,any_tie=False,reason="station_year_replay_failed") for k in WINDOWS]
            rows.extend(dict(scheme=scheme,a=r.a,b=r.b,high=r.high,low=r.low,pair=i+1,**v) for v in rr)
    d=pd.DataFrame(rows);d.to_csv(out/"moth_flight_pair_weather.csv",index=False)
    panels=[]
    for (scheme,window),g in d.groupby(["scheme","window"],sort=False):
        q=g[g.supported]
        x=dict(scheme=scheme,window=window,pairs=len(g),supported=len(q),retained=int(q.retained.sum()),
            any_reversal=int(q.any_reversal.sum()),any_tie=int(q.any_tie.sum()),
            median_early=float(q.early.median()) if len(q) else None,median_late=float(q.late.median()) if len(q) else None,
            high_positive=int(q.high_positive.sum()) if len(q) else 0,low_positive=int(q.low_positive.sum()) if len(q) else 0)
        panels.append(x);print("MOTH_FLIGHT_PANEL "+json.dumps(x,allow_nan=False),flush=True)
    comparisons=[]
    for scheme,g in d.groupby("scheme",sort=False):
        for sp in FLIGHT:
            for first,second in (("flight_day","flight_night"),("other_night","flight_night")):
                a=g[g.window.eq(sp+"_"+first)&g.supported]
                b=g[g.window.eq(sp+"_"+second)&g.supported]
                x=a.merge(b,on=["a","b"],suffixes=("_first","_second"),validate="one_to_one")
                r=dict(scheme=scheme,species=sp,first=first,second=second,common_pairs=len(x),
                    first_retained=int(x.retained_first.sum()),second_retained=int(x.retained_second.sum()),
                    second_larger_both=int(((x.early_second>x.early_first)&(x.late_second>x.late_first)).sum()),
                    median_second_minus_first_early=float((x.early_second-x.early_first).median()) if len(x) else None,
                    median_second_minus_first_late=float((x.late_second-x.late_first).median()) if len(x) else None)
                comparisons.append(r);print("MOTH_FLIGHT_COMPARISON "+json.dumps(r,allow_nan=False),flush=True)
    report=dict(status="phenology_weather_support_and_ECN_metadata_only",
        source_runs=[49087097117,49060310758,49048072597],ECN=ec,
        planned_station_years=len(keys),replayed_station_years=len(data),hourly_regimes_replayed=n_replay,
        flight_months=FLIGHT,panels=panels,comparisons=comparisons,
        warning="External generic adult flight windows, not local phenology, larval stages or realized exposure. Original annual/strong weather pairs, not reconstructed V0.36 recorder-subset support. Same selected weather archive, no organism count fit. ECN representative locations are not actual trap coordinates, and existing 2015 archive was not ECN-designed; no absence or causal claim.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("MOTH_FLIGHT_SUMMARY "+json.dumps({k:v for k,v in report.items() if k not in ("panels","comparisons")},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("original","weather","pairs","joint","historical","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.original,a.weather,a.pairs,a.joint,a.historical,a.prior,a.out)
