"""V0.37 weather-only season/UTC audit of existing ecological pair rosters."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_season_window import phase_pair,WINDOWS
from kiri.fog_observation_support import validate_ledger
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_fog_observation_support import fetch

def run(original,weather,pairs,joint,matched,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    read=lambda p:pd.read_csv(p,dtype={"station":str,"a":str,"b":str})
    o=read(pathlib.Path(original)/"stations.csv")
    w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
    if len(o)!=128 or len(w)!=237 or w.station.duplicated().any():raise ValueError("original station rosters")
    f=validate_ledger(pd.concat([read(pathlib.Path(original)/"station_year_ledger.csv"),
        read(pathlib.Path(weather)/"additional_station_years.csv")],ignore_index=True))
    p=read(pathlib.Path(pairs)/"annual_climate_pairs.csv")
    p=p[p.study_region.eq("british_isles")].copy()
    plans={"annual":oriented_pairs(p),"strong":oriented_pairs(p,True),
        "joint":oriented_pairs(read(pathlib.Path(joint)/"seasonal_stable_weather_weather_pairs.csv"))}
    if [len(q) for q in plans.values()]!=[24,18,6]:raise ValueError("frozen ecological pair rosters")
    if not set(plans["annual"].a)|set(plans["annual"].b)<=set(o.station):raise ValueError("original pair station roster")
    ids=set().union(*(set(q.high)|set(q.low) for q in plans.values()))
    positions={s.station:s for s in w.itertuples(index=False)}
    records={(r.station,int(r.year)):r for r in f.itertuples(index=False)}
    keys={(s,y) for s in ids for y in range(2021,2025)}
    if len(keys)>240 or not keys<=set(records) or not ids<=set(positions):
        raise ValueError("fixed weather acquisition support")
    print("SEASON_PLAN "+json.dumps(dict(stations=len(ids),station_years=len(keys),pairs={k:len(v) for k,v in plans.items()})),flush=True)
    jobs=[(positions[s],y,records[s,y]) for s,y in sorted(keys)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        got=list(ex.map(fetch,jobs))
    ledger=pd.DataFrame([r for r,_ in got]);ledger.to_csv(out/"weather_replay_ledger.csv",index=False)
    data={(r["station"],r["year"]):v for r,v in got if v is not None}
    rows=[]
    for scheme,p in plans.items():
        for i,r in enumerate(p.itertuples(index=False)):
            k=[(s,y) for y in range(2021,2025) for s in (r.high,r.low)]
            if all(x in data for x in k):
                a=[(data[k[j]],data[k[j+1]]) for j in range(0,8,2)]
                rr=phase_pair(a)
            else:
                rr=[dict(window=name,supported=False,early=None,late=None,retained=False,reversed_both=False,
                         any_reversal=False,any_tie=False,reason="station_year_replay_failed") for name in WINDOWS]
            rows.extend(dict(scheme=scheme,pair=i+1,a=r.a,b=r.b,high=r.high,low=r.low,**v) for v in rr)
    d=pd.DataFrame(rows)
    # Validate annual matching against the original V0.26 outputs on the
    # original pairs. Keep acquisition failures as blocked, not zero.
    replay=0
    for scheme in ("annual","strong"):
        old=read(pathlib.Path(matched)/(scheme+"_matched_pairs.csv"))
        current=d[d.scheme.eq(scheme)&d.window.eq("annual")].copy()
        q=current.merge(old[["a","b","supported","early_common","late_common"]],on=["a","b"],suffixes=("","_prior"),validate="one_to_one")
        if len(q)!=len(current) or len(q)!=len(old):raise ValueError("V0.26 weather-pair keys")
        complete=q.apply(lambda x:all((s,y) in data for s in (x.a,x.b) for y in range(2021,2025)),axis=1)
        t=q[complete]
        if not t.supported.eq(t.supported_prior).all():raise ValueError("V0.26 annual pair support replay")
        u=t[t.supported].copy();sgn=np.where(u.high.eq(u.a),1.,-1.)
        if not (np.allclose(u.early,sgn*u.early_common,atol=1e-12,rtol=1e-9) and
                np.allclose(u.late,sgn*u.late_common,atol=1e-12,rtol=1e-9)):
            raise ValueError("V0.26 annual orientation replay")
        replay+=len(t)
    d.to_csv(out/"weather_pair_windows.csv",index=False)
    panels=[]
    for (scheme,name),g in d.groupby(["scheme","window"],sort=False):
        q=g[g.supported]
        r=dict(scheme=scheme,window=name,pairs=len(g),supported=len(q),retained=int(q.retained.sum()),
            reversed_both=int(q.reversed_both.sum()),any_reversal=int(q.any_reversal.sum()),any_tie=int(q.any_tie.sum()),
            median_early=float(q.early.median()) if len(q) else None,
            median_late=float(q.late.median()) if len(q) else None,
            high_positive=int(q.high_positive.sum()) if len(q) else 0,
            low_positive=int(q.low_positive.sum()) if len(q) else 0)
        panels.append(r);print("SEASON_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    result=dict(status="fixed_pair_season_hour_observation_diagnostic",
        source_runs=[49015422983,49048072597,49066196647,49075722147],
        planned_station_years=len(keys),replayed_station_years=len(data),annual_pairs_replayed=replay,
        panels=panels,warning="Fixed annual-contrast selected pairs, overlapping schemes. Observed scheduled UTC report labels only. April-September is a generic warm-season window, not measured species activity; 00/06/12/18 UTC are clock samples, not exact day/night boundaries or hourly persistence. Common observation conditioning remains. No new fog pairs or ecological response fitted, no independent biological validation.")
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("SEASON_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("original","weather","pairs","joint","matched","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.original,a.weather,a.pairs,a.joint,a.matched,a.out)
