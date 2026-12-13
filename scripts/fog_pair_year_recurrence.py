"""V0.71 cross-year recurrence of frozen 2017 synchronous fog contrasts."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.fresh_onset_transfer import read_plan
from scripts.fresh_global_calendar import blocks,outside
from kiri.synchronous_fog_contrasts import matched_bins,standardized,day_masks,decision,HOURS,DAYS
from kiri.calendar_rank_resolution import decision_summary
from kiri.temporal_exposure import rho
YEARS=(2018,2019)
KEYS=["STATION","slot"]
COLS=KEYS+["time","fog","LATITUDE","LONGITUDE","ELEVATION"]
CALIPERS=("strict","primary","expanded")
METHODS=("cal95","gap005")
EXPECTED={"strict":{"cal95":2,"gap005":2},"primary":{"cal95":5,"gap005":12},"expanded":{"cal95":14,"gap005":35}}

def freeze(parent,plan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pathlib.Path(parent)
    meta=json.loads((p/"summary.json").read_text())
    if meta["status"]!="synchronous_matched_report_contrast_capacity":raise ValueError("wrong V0.70")
    q=pd.read_csv(p/"matched_pair_selection.csv.gz",dtype={"station_a":str,"station_b":str,"block_a":str,"block_b":str})
    q=q[q.min_days.eq(5)&q.phase.eq(0)&q.caliper.isin(CALIPERS)&q.method.isin(METHODS)].copy()
    # Freeze selection without reference outcomes or reference availability.
    cols=["caliper","method","edge","station_a","station_b","block_a","block_b","sample_delta","sample_scale","sample_gate","sample_known_slots","sample_min_days","order_cal95","order_gap005"]
    q=q[cols].copy()
    threshold=meta["scenarios"]["5"]["calibration"]["quantiles"]["0.95"]
    q["direction"]=np.where(q.method.eq("cal95"),q.order_cal95,q.order_gap005).astype(int)
    if not q.sample_gate.all() or not q.direction.isin([-1,1]).all():raise ValueError("discovery gate")
    for (c,m),g in q.groupby(["caliper","method"]):
        if len(g)!=EXPECTED[c][m] or len(set(g.station_a)|set(g.station_b))!=2*len(g):raise ValueError("frozen pair denominator")
        if m=="cal95":
            z=decision(g.sample_delta,g.sample_scale,threshold)
        else:z=np.where(g.sample_delta.abs().ge(.005),np.sign(g.sample_delta),0)
        if not np.array_equal(z,g.direction):raise ValueError("frozen sign replay")
    s,_,_=read_plan(plan)
    ids=set(q.station_a)|set(q.station_b)
    sites=s[s.id.isin(ids)].copy().sort_values("id")
    if set(sites.id)!=ids or sites.id.duplicated().any() or len(s)!=412:raise ValueError("metadata identity")
    q.to_csv(out/"frozen_pairs.csv",index=False)
    sites.to_csv(out/"frozen_sites.csv",index=False)
    r=dict(status="frozen_2017_discovery_pairs_for_recurrence",source_run=49069293666,years=list(YEARS),
       selected_pair_rows=len(q),unique_pairs=int(q[["station_a","station_b"]].drop_duplicates().shape[0]),stations=len(sites),
       counts=EXPECTED,source_q95=threshold)
    (out/"plan.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def frozen(root):
    p=pathlib.Path(root)
    r=json.loads((p/"plan.json").read_text())
    if r["status"]!="frozen_2017_discovery_pairs_for_recurrence" or r["years"]!=list(YEARS):raise ValueError("wrong freeze")
    s=pd.read_csv(p/"frozen_sites.csv",dtype={"id":str,"block":str})
    q=pd.read_csv(p/"frozen_pairs.csv",dtype={"station_a":str,"station_b":str,"block_a":str,"block_b":str})
    if len(s)!=r["stations"] or len(q)!=r["selected_pair_rows"] or set(q.station_a)|set(q.station_b)!=set(s.id) or any(k.startswith("reference") for k in q):
        raise ValueError("freeze identity")
    return r,s,q

def acquire(root,year,out):
    if year not in YEARS:raise ValueError("fixed year")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,_=frozen(root);gv.YEAR=year
    def one(r):
        key=f"{year}/{r['id']}.csv"
        d,m=gv.process((key,r["zone"]))
        ok=d.STATION.eq(r["id"])&outside(d.LONGITUDE,d.LATITUDE)&(d.LATITUDE-r["LAT"]).abs().le(.03)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)&(d.ELEVATION-r["ELEV(M)"]).abs().le(100)
        d=d[ok].copy()
        d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),str)==r["block"]].copy()
        m.update(station=r["id"],matched_rows=len(d),matched_known=int(d.fog.notna().sum()),matched_fog=int(d.fog.eq(1).sum()))
        return d[COLS],m
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();rows.append(d)
            except Exception as e:m=dict(station=fs[f]["id"],status="failed",error=repr(e))
            ledger.append(m)
    d=pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=COLS)
    if d.duplicated(KEYS).any():raise ValueError("duplicate report")
    d.to_csv(out/"reports.csv.gz",index=False)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    r=dict(status="historical_frozen_endpoint_acquisition",year=year,planned=len(s),downloaded=sum(x["status"]=="ok" for x in ledger),known=int(d.fog.notna().sum()),positive=int(d.fog.eq(1).sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def lattice(d,s,year):
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(year).all() or set(d.STATION)-set(s.id) or not d.fog.dropna().isin([0,1]).all():raise ValueError("archive identity")
    first=pd.Timestamp(year=year,month=1,day=1,tz="UTC")
    h=(d.slot-first).dt.total_seconds().to_numpy()/3600
    if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("hour grid")
    index={x:i for i,x in enumerate(s.id)}
    a=d.STATION.map(index).to_numpy(int)
    y=np.full((len(s),HOURS),np.nan);t=y.copy()
    y[a,h.astype(int)]=d.fog.to_numpy(float)
    t[a,h.astype(int)]=(d.time-first).dt.total_seconds().to_numpy()/60
    return y,t,index

def evaluate_pair(ya,ta,yb,tb):
    x,n=matched_bins(ya,ta,yb,tb)
    a,b=day_masks(0)
    return {"full":standardized(x,n,np.ones(DAYS,bool),10),
            "split_a":standardized(x,n,a,5),"split_b":standardized(x,n,b,5)}

def summarize(q):
    r=dict(selected=len(q),evaluable=int(q.full_gate.sum()),unavailable=int((~q.full_gate).sum()))
    v=q[q.full_gate].copy()
    if len(v):
        z=v.direction.to_numpy(int);o=np.sign(v.full_delta.to_numpy(float));o=np.where(v.full_delta.abs().le(1e-12),0,o).astype(int)
        r["order"]=decision_summary(z,o)
        r["same_direction_gap_ge005"]=int(((z*o>0)&v.full_delta.abs().ge(.005)).sum())
        r["median_aligned_delta"]=float(np.median(z*v.full_delta))
        r["signed_gap_rho"]=rho(v.sample_delta,v.full_delta)
    w=v[v.split_a_gate&v.split_b_gate]
    r["both_splits_evaluable"]=len(w)
    r["both_splits_same_direction"]=int(((w.direction*w.split_a_delta>1e-12)&(w.direction*w.split_b_delta>1e-12)).sum())
    return r

def run(root,annual,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    plan,s,q=frozen(root)
    paths=sorted(pathlib.Path(annual).rglob("summary.json"))
    if len(paths)!=2:raise ValueError("two annual shards")
    results=[];acq={}
    for path in paths:
        r=json.loads(path.read_text());year=r["year"]
        if year not in YEARS or year in acq or r["planned"]!=len(s):raise ValueError("annual shard")
        d=pd.read_csv(path.parent/"reports.csv.gz",dtype={"STATION":str},low_memory=False)
        ledger=pd.read_csv(path.parent/"ledger.csv",dtype={"station":str})
        if ledger.station.duplicated().any() or set(ledger.station)!=set(s.id) or set(d.STATION)-set(ledger.loc[ledger.status.eq("ok"),"station"]):raise ValueError("ledger identity")
        if (int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=(r["known"],r["positive"]):raise ValueError("report counts")
        y,t,idx=lattice(d,s,year)
        rows=[]
        for a,b in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            g=evaluate_pair(y[idx[a]],t[idx[a]],y[idx[b]],t[idx[b]])
            rows.append(dict(station_a=a,station_b=b,**{f"{k}_{c}":v for k,z in g.items() for c,v in z.items()}))
        v=q.merge(pd.DataFrame(rows),on=["station_a","station_b"],validate="many_to_one")
        for k in ("full_delta","split_a_delta","split_b_delta"):v[k]=pd.to_numeric(v[k],errors="raise").astype(float)
        results.append(v.assign(year=year));acq[str(year)]=r
    if set(acq)!=set(map(str,YEARS)):raise ValueError("missing year")
    d=pd.concat(results,ignore_index=True);d.to_csv(out/"pair_year_recurrence.csv.gz",index=False)
    report=dict(status="frozen_pair_multiyear_observed_fog_recurrence",source_plan=plan,acquisition=acq,groups={})
    for (c,m),g in d.groupby(["caliper","method"]):
        z=g.pivot(index=["station_a","station_b","direction"],columns="year",values="full_delta").reindex(columns=YEARS)
        sign=z.index.get_level_values("direction").to_numpy(int)
        ok=z.notna().all(axis=1).to_numpy()
        a=z.to_numpy(float)*sign[:,None]
        report["groups"][c+"__"+m]=dict(years={str(k):summarize(v) for k,v in g.groupby("year")},
           selected=len(z),both_years_evaluable=int(ok.sum()),both_years_same_direction=int((ok&(a>1e-12).all(axis=1)).sum()),
           both_years_same_direction_gap_ge005=int((ok&(a>=.005).all(axis=1)).sum()),
           both_years_any_reversal=int((ok&(a< -1e-12).any(axis=1)).sum()),both_years_any_tie=int((ok&(abs(a)<=1e-12).any(axis=1)).sum()))
    report["warning"]="2017 selection frozen from discovery only; 2017 reference excluded from freeze, no rematching or substitution using new-year data. 2018 and 2019 are new annual outcomes at the same endpoints, not independent spatial sites; other Kiri analyses used these years elsewhere. Geometry matched to fixed 2017 metadata, no re-estimation of climate similarity in new years. Actual simultaneous known routine reports within20min, same day/month/time weights as V0.70; full-year min10 matched days per stratum, split sensitivity min5, missing stays unknown. Target is conditional matched-report difference, not full annual physical exposure. Repeated-year sign and gap recurrence descriptive, not cross-year confidence interval or causal biological evidence. V0.70 same-year error thresholds do not guarantee interannual coverage. No biological response measured."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,keys in [("freeze",("parent","plan","out")),("acquire",("root","out")),("run",("root","annual","out"))]:
        a=sub.add_parser(mode)
        for k in keys:a.add_argument("--"+k,required=True)
        if mode=="acquire":a.add_argument("--year",required=True,type=int)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
