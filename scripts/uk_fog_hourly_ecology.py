"""V0.38 full-hour solar regime audit on exact V0.37 ecological pairs."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_hourly_ecology import HOURS,WINDOWS,phase_summary
from kiri.fog_observation_support import validate_ledger,COMMON
from kiri.fog_season_window import phase_pair
from kiri.fog_paired_biology import oriented_pairs
from scripts.global_visibility import process

def fetch(job):
    s,year,expected=job
    r=dict(station=s.station,year=year,status="blocked")
    try:
        d,_=process((f"{year}/{s.station}.csv","hourly_ecological_pair"),year=year)
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s.station:raise ValueError("station identity")
        for col,x,tol in (("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)):
            v=d[col].dropna()
            if not len(v) or np.max(abs(v-x))>tol:raise ValueError("station geometry")
        if d.slot.duplicated().any():raise ValueError("duplicate slot")
        d=d.assign(signed_offset=(d.time-d.slot).dt.total_seconds()/60).set_index("slot")
        full=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
        four=full[full.hour.isin((0,6,12,18))]
        a=d.fog.reindex(four)
        n=int(a.notna().sum());k=int(a.eq(1).sum())
        r.update(replayed_labelled=n,replayed_positive=k)
        if (n,k)!=(int(expected.labelled),int(expected.positive)):
            return dict(r,reason="annual_archive_label_count_drift"),None
        full=full[~((full.month==2)&(full.day==29))]
        h=d.fog.reindex(full).to_numpy(float)
        offset=d.signed_offset.reindex(full).to_numpy(float)
        if len(h)!=len(HOURS):raise ValueError("hourly shape")
        r.update(status="supported",reason="",hourly_known=int(np.isfinite(h).sum()),hourly_positive=int((h==1).sum()))
        return r,(h,offset)
    except Exception as e:return dict(r,reason=repr(e)[:300]),None

def run(original,weather,pairs,joint,season,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    read=lambda x:pd.read_csv(x,dtype={"station":str,"a":str,"b":str,"high":str,"low":str})
    w=read(pathlib.Path(weather)/"expanded_weather_stations.csv")
    o=read(pathlib.Path(original)/"stations.csv")
    if len(w)!=237 or len(o)!=128 or w.station.duplicated().any():raise ValueError("station roster")
    f=validate_ledger(pd.concat([read(pathlib.Path(original)/"station_year_ledger.csv"),
        read(pathlib.Path(weather)/"additional_station_years.csv")],ignore_index=True))
    p=read(pathlib.Path(pairs)/"annual_climate_pairs.csv")
    p=p[p.study_region.eq("british_isles")].copy()
    plans={"annual":oriented_pairs(p),"strong":oriented_pairs(p,True),
        "joint":oriented_pairs(read(pathlib.Path(joint)/"seasonal_stable_weather_weather_pairs.csv"))}
    if [len(q) for q in plans.values()]!=[24,18,6]:raise ValueError("V0.37 pair roster")
    ids=set().union(*(set(q.high)|set(q.low) for q in plans.values()))
    keys={(s,y) for s in ids for y in range(2021,2025)}
    if len(ids)!=56 or len(keys)!=224:raise ValueError("V0.37 station denominator")
    records={(r.station,int(r.year)):r for r in f.itertuples(index=False)}
    pos={r.station:r for r in w.itertuples(index=False)}
    if not keys<=set(records) or not ids<=set(pos):raise ValueError("archive support")
    archive=read(pathlib.Path(season)/"weather_pair_windows.csv")
    if len(archive)!=48*7 or archive.duplicated(["scheme","a","b","window"]).any():
        raise ValueError("V0.37 window roster")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        got=list(ex.map(fetch,[(pos[s],y,records[s,y]) for s,y in sorted(keys)]))
    pd.DataFrame([r for r,_ in got]).to_csv(out/"weather_replay_ledger.csv",index=False)
    data={(r["station"],r["year"]):v for r,v in got if v is not None}
    rows=[];replays=0
    four=np.asarray(HOURS.hour.isin((0,6,12,18)))
    for scheme,p in plans.items():
        for j,r in enumerate(p.itertuples(index=False)):
            k=[(s,y) for y in range(2021,2025) for s in (r.high,r.low)]
            if all(x in data for x in k):
                arrays=[(data[k[i]][0],data[k[i+1]][0],data[k[i]][1],data[k[i+1]][1]) for i in range(0,8,2)]
                # Preserve exact previous sparse matched-calendar estimand
                # before imposing actual-time synchronization or solar masks.
                old=archive[archive.scheme.eq(scheme)&archive.a.eq(r.a)&archive.b.eq(r.b)].set_index("window")
                for v in phase_pair([(h[four],l[four]) for h,l,_,_ in arrays]):
                    t=old.loc[v["window"]]
                    for c in ("supported","high_positive","low_positive","years_supported"):
                        if v[c]!=t[c]:raise ValueError("V0.37 count/support replay")
                    if v["supported"] and not np.allclose([v["early"],v["late"]],[t.early,t.late],atol=1e-12,rtol=1e-9):
                        raise ValueError("V0.37 contrast replay")
                    replays+=1
                rr=phase_summary(arrays,pos[r.high],pos[r.low])
            else:
                rr=[dict(window=name,supported=False,early=None,late=None,retained=False,reversed_both=False,
                    any_reversal=False,any_tie=False,reason="station_year_replay_failed") for name in WINDOWS]
            rows.extend(dict(scheme=scheme,pair=j+1,a=r.a,b=r.b,high=r.high,low=r.low,**v) for v in rr)
    d=pd.DataFrame(rows)
    d.to_csv(out/"hourly_pair_regimes.csv",index=False)
    panels=[]
    for (scheme,window),g in d.groupby(["scheme","window"],sort=False):
        q=g[g.supported]
        r=dict(scheme=scheme,window=window,pairs=len(g),supported=len(q),retained=int(q.retained.sum()),
            reversed_both=int(q.reversed_both.sum()),any_reversal=int(q.any_reversal.sum()),any_tie=int(q.any_tie.sum()),
            median_early=float(q.early.median()) if len(q) else None,median_late=float(q.late.median()) if len(q) else None,
            high_positive=int(q.high_positive.sum()) if len(q) else 0,low_positive=int(q.low_positive.sum()) if len(q) else 0,
            synchronous_hours=int(q.synchronous.sum()) if len(q) else 0)
        panels.append(r);print("HOURLY_ECO_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    contrast=[]
    for scheme,g in d.groupby("scheme",sort=False):
        for prefix in ("warm","cold"):
            x=g[g.window.eq(prefix+"_day")&g.supported]
            y=g[g.window.eq(prefix+"_night")&g.supported]
            a=x.merge(y,on=["a","b"],suffixes=("_day","_night"),validate="one_to_one")
            r=dict(scheme=scheme,season=prefix,both_regimes_supported=len(a),
                day_retained=int(a.retained_day.sum()),night_retained=int(a.retained_night.sum()),
                night_larger_both=int(((a.early_night>a.early_day)&(a.late_night>a.late_day)).sum()) if len(a) else 0,
                median_night_minus_day_early=float((a.early_night-a.early_day).median()) if len(a) else None,
                median_night_minus_day_late=float((a.late_night-a.late_day).median()) if len(a) else None)
            contrast.append(r);print("HOURLY_ECO_DIEL "+json.dumps(r,allow_nan=False),flush=True)
    result=dict(status="frozen_ecological_pair_hourly_solar_diagnostic",
        source_runs=[49086699473,49075722147],planned_station_years=len(keys),replayed_station_years=len(data),
        sparse_window_rows_replayed=replays,panels=panels,diel_comparisons=contrast,
        warning="Observed routine visibility labels at actual simultaneous reports <=20min apart, conditional on common availability. Solar elevation >=10 degrees at both endpoints or <=-5 at both; approximate geometry not measured light. Warm Apr-Sep/cold Oct-Mar fixed not actual species activity. Strict full-hour support may exclude synoptic-only stations; no annualization, fog duration, habitat-level exposure, biological effect or candidate promotion. Overlapping pair schemes not independent.")
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("HOURLY_ECO_SUMMARY "+json.dumps({k:v for k,v in result.items() if k not in ("panels","diel_comparisons")},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("original","weather","pairs","joint","season","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.original,a.weather,a.pairs,a.joint,a.season,a.out)
