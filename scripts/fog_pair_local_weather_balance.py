"""V0.74 frozen recurrent fog contrast sensitivity to observed local weather."""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.terrain_thermo_reference import temp
from kiri.antecedent_thermo import wind_speed
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_pair_report_ascertainment import read,COLS,EXTRA
from kiri.fog_local_weather_balance import evaluate,FIELDS,HOURS
from kiri.temporal_exposure import rho
KEYS=["STATION","slot"]
REPORT=["STATION","time","REPORT_TYPE"]
RAW_FIELDS=["t_K","td_K","wind_ms"]
EXPECTED={2018:(481359,466293,6656),2019:(488693,474017,6938)}

def metadata(root,year):
    p=pathlib.Path(root)/f"frozen-pair-report-metadata-v073-{year}"
    d=read(p/"report_metadata.csv.gz",COLS+EXTRA,year)
    if (len(d),int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=EXPECTED[year]:
        raise ValueError("V0.73 report denominator")
    return d

def weather_one(sid,q,year):
    key=f"{year}/{sid}.csv"
    with gv.session() as s:r=gv.get(s,gv.BASE+"/"+key)
    a=pd.read_csv(io.BytesIO(r.content),dtype=str,low_memory=False)
    if not {"STATION","DATE","REPORT_TYPE","TMP","DEW","WND"}<=set(a):
        raise ValueError("weather fields")
    a=a[a.STATION.eq(sid)&a.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    a["time"]=pd.to_datetime(a.DATE,utc=True,errors="coerce")
    a=a[a.time.isin(q.time)].copy()
    a["t_K"]=a.TMP.map(temp);a["td_K"]=a.DEW.map(temp);a["wind_ms"]=a.WND.map(wind_speed)
    a=a[REPORT+RAW_FIELDS].drop_duplicates()
    bad=a.groupby(REPORT)[RAW_FIELDS].transform("nunique").gt(1).any(axis=1)
    # Discard whole conflicting exact report keys, rather than choose
    # one of the inconsistent thermodynamic values.
    a=a[~bad].groupby(REPORT,as_index=False)[RAW_FIELDS].first()
    z=q.merge(a,on=REPORT,how="left",validate="many_to_one")
    m=z.td_K>z.t_K+.5
    z.loc[m,["t_K","td_K"]]=np.nan
    z["depression_K"]=z.t_K-z.td_K
    return z,dict(station=sid,status="ok",rows=len(z),complete=int(z[list(FIELDS)].notna().all(axis=1).sum()),conflict_rows=int(bad.sum()))

def acquire(root,reportroot,year,out):
    if year not in YEARS:raise ValueError("year")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,_=frozen(root);d=metadata(reportroot,year)
    if set(d.STATION)-set(s.id) or len(s)!=71:raise ValueError("endpoint identity")
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(weather_one,sid,q,year):(sid,q) for sid,q in d.groupby("STATION")}
        for f in concurrent.futures.as_completed(fs):
            sid,q=fs[f]
            try:z,r=f.result()
            except Exception as e:
                z=q.copy()
                for k in [*RAW_FIELDS,"depression_K"]:z[k]=np.nan
                r=dict(station=sid,status="failed",rows=len(z),error=repr(e))
            rows.append(z);ledger.append(r)
    z=pd.concat(rows,ignore_index=True)
    if len(z)!=len(d) or z.duplicated(KEYS).any():raise ValueError("weather denominator")
    z[KEYS+["time","REPORT_TYPE",*RAW_FIELDS,"depression_K"]].to_csv(out/"weather.csv.gz",index=False)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    r=dict(status="frozen_report_exact_key_surface_weather",year=year,rows=len(z),stations=int(z.STATION.nunique()),
        successful=sum(x["status"]=="ok" for x in ledger),complete_weather=int(z[list(FIELDS)].notna().all(axis=1).sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def lattice(d,w,s,year):
    for k in ("slot","time"):w[k]=pd.to_datetime(w[k],utc=True,errors="raise")
    if w.duplicated(KEYS).any() or len(w)!=len(d) or not w.slot.dt.year.eq(year).all():raise ValueError("weather archive keys")
    z=d.merge(w,on=KEYS,how="left",validate="one_to_one",suffixes=("","_weather"),indicator=True)
    if not z._merge.eq("both").all() or not z.time.eq(z.time_weather).all() or not z.REPORT_TYPE.eq(z.REPORT_TYPE_weather).all():raise ValueError("report replay")
    finite=z[["t_K","td_K"]].notna().all(axis=1)
    if not np.allclose(z.loc[finite,"depression_K"],z.loc[finite,"t_K"]-z.loc[finite,"td_K"],rtol=0,atol=1e-10):raise ValueError("depression identity")
    first=pd.Timestamp(year=year,month=1,day=1,tz="UTC")
    idx={x:i for i,x in enumerate(s.id)}
    h=(z.slot-first).dt.total_seconds().to_numpy()/3600
    if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("hour lattice")
    a=z.STATION.map(idx).to_numpy(int);b=h.astype(int)
    arrays={k:np.full((len(s),HOURS),np.nan) for k in ("fog","time",*FIELDS)}
    vals={"fog":z.fog,"time":(z.time-first).dt.total_seconds()/60,**{k:z[k] for k in FIELDS}}
    for k,v in vals.items():arrays[k][a,b]=v.to_numpy(float)
    return {sid:{k:v[i] for k,v in arrays.items()} for sid,i in idx.items()}

def summarize(q):
    v=q[q.gate].copy();a=v.direction*v.delta
    r=dict(selected=len(q),evaluable=len(v),unavailable=len(q)-len(v),same=int(a.gt(1e-12).sum()),
      opposite=int(a.lt(-1e-12).sum()),ties=int(a.abs().le(1e-12).sum()),gap_ge005=int(a.ge(.005).sum()))
    if len(v):r.update(median_aligned_delta=float(a.median()),median_known_slots=float(v.known_slots.median()))
    return r

def contrast_rows(sa,sb,minimum,stats):
    # The support threshold and the actual minimum among 48 strata
    # are distinct quantities. Do not overwrite either.
    rows=[]
    for mode,r in stats.items():
        r=dict(r)
        observed_min=r.pop("min_days")
        rows.append(dict(station_a=sa,station_b=sb,min_days=minimum,
            observed_min_days=observed_min,weather_mode=mode,**r))
    return rows

def run(root,reportroot,weatherroot,recurrence,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root);rr=pd.read_csv(pathlib.Path(recurrence)/"pair_year_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(rr)!=140 or len(q)!=70 or len(s)!=71:raise ValueError("frozen denominator")
    result=[];support={}
    for year in YEARS:
        d=metadata(reportroot,year)
        wroot=pathlib.Path(weatherroot)/f"frozen-pair-local-weather-v074-{year}"
        w=pd.read_csv(wroot/"weather.csv.gz",dtype={"STATION":str})
        info=json.loads((wroot/"summary.json").read_text())
        if info["status"]!="frozen_report_exact_key_surface_weather" or info["year"]!=year or info["rows"]!=len(w):raise ValueError("weather summary")
        support[str(year)]=info
        a=lattice(d,w,s,year);rows=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            for minimum in (10,5):
                z=evaluate(a[sa],a[sb],minimum)
                rows.extend(contrast_rows(sa,sb,minimum,z))
        z=q.merge(pd.DataFrame(rows),on=["station_a","station_b"],validate="many_to_many").assign(year=year)
        z["delta"]=pd.to_numeric(z.delta,errors="raise").astype(float)
        x=z[z.min_days.eq(10)&z.weather_mode.eq("original")].merge(rr[rr.year.eq(year)][["station_a","station_b","caliper","method","full_gate","full_delta"]],on=["station_a","station_b","caliper","method"],validate="one_to_one")
        if len(x)!=70 or not x.gate.eq(x.full_gate).all() or not np.allclose(x.delta,x.full_delta,rtol=0,atol=1e-12,equal_nan=True):
            raise ValueError("V0.71 statistic replay")
        result.append(z)
    d=pd.concat(result,ignore_index=True);d.to_csv(out/"pair_local_weather_balance.csv.gz",index=False)
    report=dict(status="frozen_pair_observed_local_weather_sensitivity",source_runs=[49070245428,49069648423],
        support=support,groups={})
    for (c,m,n),g in d.groupby(["caliper","method","min_days"]):
        r=dict(years={str(y):{k:summarize(v) for k,v in w.groupby("weather_mode")} for y,w in g.groupby("year")},both_years={},common_pair_years={})
        for k,v in g.groupby("weather_mode"):
            w=v.assign(aligned=v.direction*v.delta).pivot(index=["station_a","station_b"],columns="year",values="aligned").reindex(columns=YEARS)
            a=w.to_numpy(float);ok=np.isfinite(a).all(axis=1)
            r["both_years"][k]=dict(selected=len(w),both_evaluable=int(ok.sum()),both_same_direction=int((ok&(a>1e-12).all(axis=1)).sum()),
              both_gap_ge005=int((ok&(a>=.005).all(axis=1)).sum()),both_any_reversal=int((ok&(a< -1e-12).any(axis=1)).sum()))
        for lag in (0,1):
            orig=g[g.weather_mode.eq(f"lag{lag}_complete")][["station_a","station_b","year","gate","delta","known_slots"]]
            for name in ("primary","strict"):
                k=f"lag{lag}_{name}"
                z=g[g.weather_mode.eq(k)].merge(orig,on=["station_a","station_b","year"],validate="one_to_one",suffixes=("","_complete"))
                v=z[z.gate&z.gate_complete]
                r["common_pair_years"][k]=dict(pair_years=len(v),
                  median_complete_aligned=float((v.direction*v.delta_complete).median()) if len(v) else None,
                  median_matched_aligned=float((v.direction*v.delta).median()) if len(v) else None,
                  median_change=float((v.direction*(v.delta-v.delta_complete)).median()) if len(v) else None,
                  median_hour_retention=float((v.known_slots/v.known_slots_complete).median()) if len(v) else None,
                  rho=rho(v.delta,v.delta_complete))
        report["groups"][f"{c}__{m}__min{n}"]=r
    report["warning"]="Frozen 2017 discovery pairs, reused 2018/19 outcomes. Exact report-key actual station TMP/DEW/WND; conflicting duplicate weather keys omitted, failures kept missing. Same nominal hour and actual report spacing<=20min. Current-hour and one-hour antecedent matched meteorology; antecedent requires both actual 40–80min prior report intervals and prior pair reports within20min. Fixed absolute differences T<=2K, depression<=1K, wind<=1m/s, strict 1/.5/.5; full 48 month-time strata min10 matched days, min5 sensitivity. Same weighting as V0.71; comparison with weather-complete support on common eligible pair-years, not identical hours or causal effects. Current humidity and temperature can be consequences of fog; antecedent may already contain fog, not exogenous treatment. Local weather is still point measurement and measurement errors may differ. No precipitation or land-cover control. No imputation or rematching, no new independent year, no annual physical fog or biological effect claim."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],support=support,groups={k:dict(both_years=v["both_years"],common=v["common_pair_years"]) for k,v in report["groups"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("acquire")
    for k in ("root","reportroot","out"):a.add_argument("--"+k,required=True)
    a.add_argument("--year",required=True,type=int)
    a=sub.add_parser("run")
    for k in ("root","reportroot","weatherroot","recurrence","out"):a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());mode=a.pop("mode");globals()[mode](**a)
