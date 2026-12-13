"""V0.65: replay six frozen hybrid calendars on the full 2017 ISD panel.

New annual report acquisition; no 2017 outcomes used to change calendar,
station selection, geometry tolerance or eligibility. Reuse V0.58 metadata.
"""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.fresh_onset_transfer import read_plan
from scripts.fresh_global_calendar import blocks,outside
from scripts.hybrid_calendar_audit import evaluate,paired,summary_phases
from kiri.hybrid_calendar import schedules,measure,BUDGET
from kiri.observed_calendar_sampling import HOURS as TEMPLATE
from kiri.fog_persistence import positive_runs
YEAR=2017
FIRST=pd.Timestamp("2017-01-01",tz="UTC")
HOURS=pd.date_range(FIRST,periods=8760,freq="h")
KEYS=["STATION","slot"]
COLS=KEYS+["time","fog","LATITUDE","LONGITUDE","ELEVATION"]

def acquire(root,out,shard,nshards=4):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s,_,_=read_plan(root)
    if len(s)!=412 or not 0<=shard<nshards:raise ValueError("wrong frozen plan")
    s=s.sort_values("id").iloc[shard::nshards]
    gv.YEAR=YEAR
    def one(r):
        d,m=gv.process((r["source_key"],r["zone"]))
        ok=d.STATION.eq(r["id"])&outside(d.LONGITUDE,d.LATITUDE)&(d.LATITUDE-r["LAT"]).abs().le(.03)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)&(d.ELEVATION-r["ELEV(M)"]).abs().le(100)
        d=d[ok].copy()
        d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),str)==r["block"]].copy()
        m.update(station=r["id"],matched_rows=len(d))
        return d[COLS],m
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();rows.append(d)
            except Exception as e:m=dict(status="failed",station=fs[f]["id"],error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no reports")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(KEYS).any():raise ValueError("duplicate annual reports")
    d.to_csv(out/"annual_reports.csv.gz",index=False)
    n=sum(r["status"]=="ok" for r in ledger)
    print(json.dumps(dict(status="annual_2017_archive_acquisition",shard=shard,planned=len(s),downloaded=n,rows=len(d),known=int(d.fog.notna().sum()),fog=int(d.fog.eq(1).sum()))))
    if n<.8*len(s):raise RuntimeError("station acquisition gate")

def read(path):
    d=pd.read_csv(path,usecols=COLS,dtype={"STATION":str},low_memory=False)
    for k in ("time","slot"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(YEAR).all() or not d.fog.dropna().isin([0,1]).all():raise ValueError("report identity")
    return d

def replay(d,old,slots,successful):
    # Compare only successfully re-acquired stations; failures remain in
    # planned denominator and are not replaced by other stations.
    a=d[d.slot.isin(slots)].copy();b=old[old.STATION.isin(successful)].copy()
    ck=a.merge(b,on=KEYS,how="outer",validate="one_to_one",suffixes=("","_old"),indicator=True)
    if not ck._merge.eq("both").all():raise ValueError("V0.58 sparse keys changed")
    if not ck.time.eq(ck.time_old).all() or not np.allclose(ck.fog,ck.fog_old,rtol=0,atol=0,equal_nan=True):raise ValueError("V0.58 observation mismatch")
    for k in ("LATITUDE","LONGITUDE","ELEVATION"):
        if not np.allclose(ck[k],ck[k+"_old"],rtol=0,atol=1e-9):raise ValueError("V0.58 geometry drift")
    return len(ck)

def run(root,annual,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    sites,c,_=read_plan(root)
    if len(sites)!=412 or not np.array_equal(HOURS.month,TEMPLATE.month) or not np.array_equal(HOURS.day,TEMPLATE.day) or not np.array_equal(HOURS.hour,TEMPLATE.hour):raise ValueError("non-leap calendar alignment")
    paths=sorted(pathlib.Path(annual).rglob("annual_reports.csv.gz"))
    ledgers=sorted(pathlib.Path(annual).rglob("ledger.csv"))
    oldpaths=sorted(pathlib.Path(prior).rglob("reports.csv.gz"))
    if len(paths)!=4 or len(oldpaths)!=4 or len(ledgers)!=4:raise ValueError("four pinned shards")
    d=pd.concat([read(p) for p in paths],ignore_index=True)
    old=pd.concat([read(p) for p in oldpaths],ignore_index=True)
    ledger=pd.concat([pd.read_csv(p,dtype={"station":str}) for p in ledgers],ignore_index=True)
    if ledger.station.duplicated().any() or set(ledger.station)!=set(sites.id):raise ValueError("ledger coverage")
    successful=set(ledger.loc[ledger.status.eq("ok"),"station"])
    if d.duplicated(KEYS).any() or set(d.STATION)-successful or old.duplicated(KEYS).any():raise ValueError("duplicate/source identity")
    if len(old)!=217778 or int(old.fog.notna().sum())!=155685 or int(old.fog.eq(1).sum())!=1513:raise ValueError("old sparse denominator")
    replay_rows=replay(d,old,c.slot,successful)
    by={k:v for k,v in d.groupby("STATION")}
    cal=schedules();rows=[];dense=[];full=np.ones(len(HOURS),bool)
    if len(cal)!=108:raise ValueError("V0.64 calendar drift")
    for r in sites.to_dict("records"):
        sid=r["id"];g=by.get(sid,d.iloc[:0])
        idx=((g.slot-FIRST).dt.total_seconds()/3600).to_numpy()
        if not np.equal(idx,idx.astype(int)).all() or ((idx<0)|(idx>=len(HOURS))).any():raise ValueError("hour lattice")
        y=np.full(len(HOURS),np.nan);t=y.copy()
        y[idx.astype(int)]=g.fog.to_numpy(float);t[idx.astype(int)]=(g.time-FIRST).dt.total_seconds().to_numpy()/60
        a=measure(y,t,full)
        months=sum(np.isfinite(y[HOURS.month==m]).mean()>=.5 for m in range(1,13))
        ok=a["coverage"]>=.7 and months>=10
        bounded=[x for x in positive_runs(y,t) if x["bounded_by_clear"]]
        info=dict(STATION=sid,block=r["block"],zone=r["zone"],elev_class=r["elev_class"],dense_eligible=bool(ok))
        dense.append(dict(**info,months_ge50=int(months),**{"dense_"+k:v for k,v in a.items()}))
        refs={}
        for (dp,cp,fam),(m,ref) in cal.items():
            if dp not in refs:refs[dp]=measure(y,t,ref)
            a=measure(y,t,m);b=refs[dp]
            hits=[int(m[x["start"]:x["end"]+1].sum()) for x in bounded]
            rows.append(dict(**info,day_phase=dp,clock_phase=cp,family=fam,
                **{"sample_"+k:v for k,v in a.items()},**{"reference_"+k:v for k,v in b.items()},
                bounded_runs=len(hits),captured=sum(n>0 for n in hits),captured_twice=sum(n>=2 for n in hits)))
    q=pd.DataFrame(rows);z=pd.DataFrame(dense)
    if len(q)!=412*108 or not q.sample_planned.eq(BUDGET).all() or not q.reference_planned.eq(3000).all() or int(z.dense_known.sum())!=int(d.fog.notna().sum()):raise ValueError("denominator")
    q.to_csv(out/"site_hybrid_calendar_2017.csv.gz",index=False)
    z.to_csv(out/"dense_reference_2017.csv",index=False)
    eligible=q[q.dense_eligible].copy()
    report=dict(status="independent_year_geometry_hybrid_calendar_2017",source_plan_run=49058648262,design_run=49065751652,
        planned_stations=len(sites),downloaded=len(successful),planned_hours=len(sites)*8760,known_labels=int(d.fog.notna().sum()),
        positive_labels=int(d.fog.eq(1).sum()),sparse_replay_rows=replay_rows,
        dense_eligible_sites=int(z.dense_eligible.sum()),dense_eligible_positive_sites=int((z.dense_eligible&z.dense_fg.gt(0)).sum()),
        dense_eligible_zones=int(z.loc[z.dense_eligible,"zone"].nunique()),calendars=len(cal),primary={},phase_ranges={},paired={},elevation_support={})
    for name,g in z.groupby("elev_class"):
        report["elevation_support"][name]=dict(planned=len(g),dense_eligible=int(g.dense_eligible.sum()),positive_dense_eligible=int((g.dense_eligible&g.dense_fg.gt(0)).sum()),known=int(g.dense_known.sum()))
    for group,v in [("dense_eligible",eligible),("all_planned",q)]:
        u=v[v.day_phase.eq(0)&v.clock_phase.eq(0)]
        report["primary"][group]={k:evaluate(g) for k,g in u.groupby("family")}
        report["phase_ranges"][group]=summary_phases(v)
    u=eligible[eligible.day_phase.eq(0)&eligible.clock_phase.eq(0)]
    report["support_gate"]=bool(report["dense_eligible_sites"]>=30 and report["dense_eligible_zones"]>=5 and report["dense_eligible_positive_sites"]>=5)
    if report["support_gate"]:
        for a,b in [("spread6","triplets2"),("pairs3","triplets2"),("triplets2","block6"),("triplets2","block12"),("triplets2","block24")]:
            report["paired"][a+"__"+b]=paired(u,a,b)
    report["warning"]="Frozen V0.64 six families and 108 calendar placements applied without modification to 2017 full annual archive. Non-leap month/day/hour geometry identical to 2021. Stations disjoint from 2021 and 2019 temporal plans, but 2017 sparse V0.58 outcomes previously inspected; not untouched for every project hypothesis. Exact sparse observation replay on all successful stations; acquisition failures remain planned unknown. Dense eligibility and phase sensitivity unchanged. All outcomes are report-state frequency/adjacent transitions, not continuous fog or true annual exposure. Shared reference outside candidate days is independent of sample observations, but seasonal/hour distributions need not exactly coincide. Persistence compares selected sites with sufficient positive starts, so cross-family rho alone not proof of superiority. No new fit, no weather download, no biological response or layer release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],planned_stations=report["planned_stations"],downloaded=report["downloaded"],known_labels=report["known_labels"],positive_labels=report["positive_labels"],dense_eligible_sites=report["dense_eligible_sites"],dense_eligible_zones=report["dense_eligible_zones"],support_gate=report["support_gate"],elevation_support=report["elevation_support"],primary=report["primary"]["dense_eligible"],phase_ranges=report["phase_ranges"]["dense_eligible"],paired=report["paired"]),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("acquire")
    for k in ("root","out"):a.add_argument("--"+k,required=True)
    a.add_argument("--shard",required=True,type=int)
    b=sub.add_parser("audit")
    for k in ("root","annual","prior","out"):b.add_argument("--"+k,required=True)
    a=vars(p.parse_args());m=a.pop("mode")
    if m=="acquire":acquire(**a)
    else:run(**a)
