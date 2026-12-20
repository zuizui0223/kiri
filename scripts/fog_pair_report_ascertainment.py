"""V0.73 report-format and visibility ascertainment audit of recurrent fog pairs."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.fog_pair_year_recurrence import frozen,KEYS,COLS
from scripts.fresh_global_calendar import blocks,outside
from kiri.synchronous_fog_contrasts import HOURS,DAYS,day_masks
from kiri.fog_report_ascertainment import measure,MODES
from kiri.temporal_exposure import rho

YEARS=(2017,2018,2019)
EXTRA=["REPORT_TYPE","visibility_m","manual_weather_codes","automated_weather_codes","weather_code_available"]

def acquire(root,year,out):
    if year not in YEARS:raise ValueError("year")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,_=frozen(root);gv.YEAR=year
    def one(r):
        d,m=gv.process((f"{year}/{r['id']}.csv",r["zone"]))
        ok=d.STATION.eq(r["id"])&outside(d.LONGITUDE,d.LATITUDE)&(d.LATITUDE-r["LAT"]).abs().le(.03)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)&(d.ELEVATION-r["ELEV(M)"]).abs().le(100)
        d=d[ok].copy();d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),str)==r["block"]].copy()
        m.update(station=r["id"],matched_rows=len(d),matched_known=int(d.fog.notna().sum()),matched_fog=int(d.fog.eq(1).sum()))
        return d[COLS+EXTRA],m
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();rows.append(d)
            except Exception as e:m=dict(station=fs[f]["id"],status="failed",error=repr(e))
            ledger.append(m)
    d=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=COLS+EXTRA)
    if d.duplicated(KEYS).any():raise ValueError("duplicate reports")
    d.to_csv(out/"report_metadata.csv.gz",index=False);pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    r=dict(status="frozen_endpoint_report_metadata",year=year,planned=len(s),downloaded=sum(x["status"]=="ok" for x in ledger),
        rows=len(d),known=int(d.fog.notna().sum()),fog=int(d.fog.eq(1).sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def read(path,cols,year):
    q=pd.read_csv(path,usecols=cols,dtype={"STATION":str},low_memory=False)
    for k in ("time","slot"):q[k]=pd.to_datetime(q[k],utc=True,errors="raise")
    if q.duplicated(KEYS).any() or not q.slot.dt.year.eq(year).all() or not q.fog.dropna().isin([0,1]).all():raise ValueError("archive identity")
    return q

def replay(new,old,successful):
    q=old[old.STATION.isin(successful)].copy()
    a=new[COLS].merge(q[COLS],on=KEYS,how="outer",validate="one_to_one",suffixes=("","_old"),indicator=True)
    if not a._merge.eq("both").all() or not a.time.eq(a.time_old).all():raise ValueError("archived observation keys changed")
    for k in ("fog","LATITUDE","LONGITUDE","ELEVATION"):
        if not np.allclose(a[k],a[k+"_old"],rtol=0,atol=1e-10,equal_nan=True):raise ValueError("archived field changed "+k)
    return len(a)

def lattice(d,s,year):
    if set(d.STATION)-set(s.id) or not d.REPORT_TYPE.isin(["FM-12","FM-15"]).all() or not d.weather_code_available.isin([True,False]).all():
        raise ValueError("report identity")
    if not d.visibility_m.dropna().between(0,160000).all():raise ValueError("visibility domain")
    # Check that decoder code-availability flag equals the archived lists.
    code=d.manual_weather_codes.notna()|d.automated_weather_codes.notna()
    if not code.eq(d.weather_code_available).all():raise ValueError("weather code flag identity")
    first=pd.Timestamp(year=year,month=1,day=1,tz="UTC")
    h=(d.slot-first).dt.total_seconds().to_numpy()/3600
    if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("hour lattice")
    idx={sid:i for i,sid in enumerate(s.id)}
    a=d.STATION.map(idx).to_numpy(int);b=h.astype(int)
    matrices={k:np.full((len(s),HOURS),np.nan) for k in ("fog","time","visibility","code","type")}
    values={"fog":d.fog,"time":(d.time-first).dt.total_seconds()/60,"visibility":d.visibility_m,
        "code":d.weather_code_available.astype(int),"type":d.REPORT_TYPE.map({"FM-12":12,"FM-15":15})}
    for k,v in values.items():matrices[k][a,b]=v.to_numpy(float)
    return {sid:{k:v[i] for k,v in matrices.items()} for sid,i in idx.items()}

def summarize(g):
    r=dict(selected=len(g),evaluable=int(g.gate.sum()),unavailable=int((~g.gate).sum()))
    q=g[g.gate].copy()
    if not len(q):return r
    z=q.direction*q.delta
    r.update(same_direction=int(z.gt(1e-12).sum()),opposite_direction=int(z.lt(-1e-12).sum()),
        ties=int(z.abs().le(1e-12).sum()),median_aligned_delta=float(z.median()),
        median_known_slots=float(q.known_slots.median()),aligned_gap_ge005=int(z.ge(.005).sum()))
    return r

def classification_bounds(g):
    """Orient the worst-case contrast using only the fixed discovery direction."""
    keys=["station_a","station_b","year","frame","direction"]
    z=g[g["mode"].isin(["contrast_lower_valid_visibility","contrast_upper_valid_visibility"])]
    w=z.pivot(index=keys,columns="mode",values="delta").reset_index()
    lo=w["contrast_lower_valid_visibility"].to_numpy(float)
    hi=w["contrast_upper_valid_visibility"].to_numpy(float)
    if not np.array_equal(np.isfinite(lo),np.isfinite(hi)):
        raise ValueError("bound support mismatch")
    ok=np.isfinite(lo)
    if np.any(lo[ok]>hi[ok]+1e-12):raise ValueError("bound inversion")
    direction=w.direction.to_numpy(int)
    if not np.isin(direction,[-1,1]).all():raise ValueError("direction")
    w["aligned_lower"]=np.where(direction==1,lo,-hi)
    w["aligned_upper"]=np.where(direction==1,hi,-lo)
    w["evaluable"]=ok
    w["robust_same"]=ok&(w.aligned_lower>1e-12)
    w["robust_opposite"]=ok&(w.aligned_upper< -1e-12)
    return w

def summarize_bounds(w):
    v=w[w.evaluable]
    r=dict(selected=len(w),evaluable=len(v),robust_same=int(v.robust_same.sum()),
        robust_opposite=int(v.robust_opposite.sum()),unresolved=int((~v.robust_same&~v.robust_opposite).sum()),
        robust_gap_ge005=int(v.aligned_lower.ge(.005).sum()))
    if len(v):
        r.update(median_aligned_lower=float(v.aligned_lower.median()),
                 median_aligned_upper=float(v.aligned_upper.median()),
                 median_width=float((v.aligned_upper-v.aligned_lower).median()))
    return r

def run(root,metadata,annual2017,annual,recurrence,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    rr=pd.read_csv(pathlib.Path(recurrence)/"pair_year_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(rr)!=140:raise ValueError("V0.71 denominator")
    paths=sorted(pathlib.Path(metadata).rglob("summary.json"))
    if len(paths)!=3:raise ValueError("three metadata years")
    originals=sorted(pathlib.Path(annual2017).rglob("annual_reports.csv.gz"))
    if len(originals)!=4:raise ValueError("2017 four shards")
    previous2017=pd.concat([read(x,COLS,2017) for x in originals],ignore_index=True)
    previous2017=previous2017[previous2017.STATION.isin(s.id)].copy()
    results=[];acq={};replay_count=0
    for path in paths:
        info=json.loads(path.read_text());year=info["year"]
        if info["status"]!="frozen_endpoint_report_metadata" or year not in YEARS or str(year) in acq or info["planned"]!=len(s):raise ValueError("metadata parent")
        d=read(path.parent/"report_metadata.csv.gz",COLS+EXTRA,year)
        ledger=pd.read_csv(path.parent/"ledger.csv",dtype={"station":str})
        if ledger.station.duplicated().any() or set(ledger.station)!=set(s.id):raise ValueError("ledger identity")
        successful=set(ledger.loc[ledger.status.eq("ok"),"station"])
        if len(successful)!=info["downloaded"] or set(d.STATION)-successful:raise ValueError("acquisition identity")
        if (len(d),int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=(info["rows"],info["known"],info["fog"]):raise ValueError("metadata counts")
        old=previous2017 if year==2017 else read(pathlib.Path(annual)/f"frozen-pair-annual-v071-{year}"/"reports.csv.gz",COLS,year)
        info["replayed_rows"]=replay(d,old,successful);replay_count+=info["replayed_rows"];acq[str(year)]=info
        arrays=lattice(d,s,year)
        a,b=day_masks(0)
        frames=[("full",np.ones(DAYS,bool),10),("discovery",a,5),("reference",b,5)] if year==2017 else [("full",np.ones(DAYS,bool),10)]
        rows=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            for frame,mask,minimum in frames:
                z=measure(arrays[sa],arrays[sb],mask,minimum)
                rows.extend(dict(station_a=sa,station_b=sb,frame=frame,mode=k,**v) for k,v in z.items())
        z=q.merge(pd.DataFrame(rows),on=["station_a","station_b"],validate="many_to_many")
        z["delta"]=pd.to_numeric(z.delta,errors="raise").astype(float)
        # Independently replay the original statistic, only where both
        # endpoints were successfully reacquired.
        m=z.station_a.isin(successful)&z.station_b.isin(successful)&z["mode"].eq("fog_original")
        if year==2017:
            x=z[m&z.frame.eq("discovery")]
            if not x.gate.all() or not np.allclose(x.delta,x.sample_delta,rtol=0,atol=1e-12):raise ValueError("2017 discovery replay")
        else:
            x=z[m&z.frame.eq("full")].merge(rr[rr.year.eq(year)][["station_a","station_b","caliper","method","full_gate","full_delta"]],on=["station_a","station_b","caliper","method"],validate="one_to_one")
            if len(x)!=int((m&z.frame.eq("full")).sum()) or not x.gate.eq(x.full_gate).all() or not np.allclose(x.delta,x.full_delta,rtol=0,atol=1e-12,equal_nan=True):raise ValueError("V0.71 statistic replay")
        results.append(z.assign(year=year))
    d=pd.concat(results,ignore_index=True);d.to_csv(out/"pair_report_ascertainment.csv.gz",index=False)
    report=dict(status="frozen_pair_report_ascertainment_sensitivity",source_run=49069648423,
      frozen_pairs=p["unique_pairs"],stations=len(s),acquisition=acq,replayed_rows=replay_count,groups={})
    bounds_tables=[]
    for (c,m),g in d.groupby(["caliper","method"]):
        r={"by_year":{},"both_years":{}}
        bounds=classification_bounds(g)
        bounds_tables.append(bounds.assign(caliper=c,method=m))
        r["classification_bounds"]={"by_year":{f"{year}_{frame}":summarize_bounds(v) for (year,frame),v in bounds.groupby(["year","frame"])}}
        z=bounds[bounds.year.isin([2018,2019])&bounds.frame.eq("full")]
        w=z.pivot(index=["station_a","station_b"],columns="year",values="aligned_lower").reindex(columns=[2018,2019]).to_numpy(float)
        ok=np.isfinite(w).all(axis=1)
        r["classification_bounds"]["both_years"]=dict(selected=len(w),both_evaluable=int(ok.sum()),
            both_robust_same=int((ok&(w>1e-12).all(axis=1)).sum()),
            both_robust_gap_ge005=int((ok&(w>=.005).all(axis=1)).sum()))
        for (year,frame),v in g.groupby(["year","frame"]):
            r["by_year"][f"{year}_{frame}"]={k:summarize(w) for k,w in v.groupby("mode")}
        for k,v in g[g.year.isin([2018,2019])&g.frame.eq("full")].groupby("mode"):
            w=v.assign(aligned=v.direction*v.delta).pivot(index=["station_a","station_b"],columns="year",values="aligned").reindex(columns=[2018,2019])
            a=w.to_numpy(float);ok=np.isfinite(a).all(axis=1)
            r["both_years"][k]=dict(selected=len(w),both_evaluable=int(ok.sum()),both_same_direction=int((ok&(a>1e-12).all(axis=1)).sum()),
              both_any_reversal=int((ok&(a< -1e-12).any(axis=1)).sum()),both_gap_ge005=int((ok&(a>=.005).all(axis=1)).sum()))
        # Paired sensitivity on common eligible pair-years, not a causal decomposition.
        r["common_pair_year_comparisons"]={}
        full=g[g.year.isin([2018,2019])&g.frame.eq("full")]
        orig=full[full["mode"].eq("fog_original")][["station_a","station_b","year","gate","delta"]]
        for k in ("fog_same_report_type","fog_both_codes","fog_same_type_both_codes","low_visibility_all","confirmed_fog_all_visibility","unclassified_low_visibility"):
            z=full[full["mode"].eq(k)].merge(orig,on=["station_a","station_b","year"],validate="one_to_one",suffixes=("","_original"))
            z=z[z.gate&z.gate_original]
            r["common_pair_year_comparisons"][k]=dict(pair_years=len(z),
                median_original_aligned=float((z.direction*z.delta_original).median()) if len(z) else None,
                median_sensitivity_aligned=float((z.direction*z.delta).median()) if len(z) else None,
                median_change=float((z.direction*(z.delta-z.delta_original)).median()) if len(z) else None,
                rho=rho(z.delta,z.delta_original))
        report["groups"][c+"__"+m]=r
    pd.concat(bounds_tables,ignore_index=True).to_csv(out/"pair_classification_bounds.csv.gz",index=False)
    report["warning"]="Same frozen V0.71 selected pairs and discovery direction, no new selection. Reacquire exact ISD routine reports with report format, visibility and weather code flag; replay original rows and statistics for successful endpoints. Original annual matched-known fog contrast versus same report type, both weather codes available, and both restrictions. Conditioning on explicit codes is outcome-dependent (especially clear reports); different support/denominators and reduced contrast cannot by itself prove coding artifact. All valid visibility report pairs: low visibility (<1000m) partitions exactly into confirmed fog and unclassified low visibility; unclassified is not necessarily rain or snow, not known fog absence. Code availability among high-visibility observations and report-type fractions are ascertainment diagnostics, not independent causal controls. Visibility also is measured by station-specific systems and not independent droplet truth. Reuse 2017 discovery/reference and 2018/2019 years; no new independent year, no change in climate matching, no biological effect, no claim of absolute annual exposure. Report missing support explicitly. Additional conditional classification bounds set confirmed low-visibility FG positive, high visibility non-FG by the visibility threshold, and allow each unclassified low-visibility report to be FG or non-FG. A-B lower=confirmed_A-lowvis_B, upper=lowvis_A-confirmed_B on identical matched valid visibility observations and positive calendar weights. No false-positive correction or missing-visibility imputation; bounds are not physical fog truth or confidence intervals."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],acquisition=acq,groups={k:dict(both_years=v["both_years"],common=v["common_pair_year_comparisons"],bounds=v["classification_bounds"]) for k,v in report["groups"].items()}),allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("acquire")
    for k in ("root","out"):a.add_argument("--"+k,required=True)
    a.add_argument("--year",type=int,required=True)
    a=sub.add_parser("run")
    for k in ("root","metadata","annual2017","annual","recurrence","out"):a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
