"""V0.64 fixed-budget hybrid sampling on the observed 2021 hourly panel.

All six alternatives share the same disjoint reference for a given phase.
No model fit, no optimization using fog outcomes, no new retrieval.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.hybrid_calendar import schedules,measure,BUDGET,FAMILIES,DAY_PHASES,CLOCK_PHASES
from kiri.observed_calendar_sampling import HOURS,FIRST
from kiri.fog_persistence import positive_runs
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_climate_cv import zone_gain
from scripts.satellite_station_panel import heldout

def ratio(a,b):return float(a/b) if b else None

def evaluate(q):
    if not len(q):return {"sites":0}
    r=dict(sites=len(q),planned=int(q.sample_planned.sum()),known=int(q.sample_known.sum()),
      positive=int(q.sample_fg.sum()),actual_edges=int(q.sample_edges.sum()),nominal_edges=int(q.sample_nominal_edges.sum()),
      bounded_runs=int(q.bounded_runs.sum()),captured=int(q.captured.sum()),captured_twice=int(q.captured_twice.sum()))
    r["known_fraction"]=ratio(r["known"],r["planned"])
    r["run_capture"]=ratio(r["captured"],r["bounded_runs"])
    r["run_capture_twice"]=ratio(r["captured_twice"],r["bounded_runs"])
    a=q[q.sample_known.ge(30)&q.reference_known.ge(30)]
    e=a[a.sample_edges.ge(30)&a.reference_edges.ge(30)]
    p=e[e.sample_previous_positive.ge(10)&e.reference_previous_positive.ge(10)]
    r["frequency"]=rate_metrics(a.reference_rate,a.sample_rate)
    r["onset"]=rate_metrics(e.reference_onset_rate,e.sample_onset_rate)
    r["joint"]=rate_metrics(e.reference_joint_rate,e.sample_joint_rate)
    r["persistence"]=rate_metrics(p.reference_persistence,p.sample_persistence)
    n=int(a.reference_fg.gt(0).sum())
    r["zero_sample_at_positive_reference"]=ratio(int((a.reference_fg.gt(0)&a.sample_fg.eq(0)).sum()),n)
    return r

def paired(q,a,b):
    u=q[q.family.eq(a)];v=q[q.family.eq(b)]
    cols=["STATION","block","sample_known","reference_known","sample_rate","reference_rate","sample_edges","reference_edges",
      "sample_previous_positive","reference_previous_positive","sample_onset_rate","reference_onset_rate","sample_persistence","reference_persistence"]
    z=u[cols].merge(v[cols],on=["STATION","block"],validate="one_to_one",suffixes=("_a","_b"))
    if len(z)!=len(u) or len(z)!=len(v):raise ValueError("site mismatch")
    for k in ("reference_known","reference_rate","reference_edges","reference_previous_positive","reference_onset_rate","reference_persistence"):
        if not np.allclose(z[k+"_a"],z[k+"_b"],rtol=0,atol=1e-12,equal_nan=True):raise ValueError("different reference "+k)
    x=z[z.sample_known_a.ge(30)&z.sample_known_b.ge(30)&z.reference_known_a.ge(30)]
    e=x[x.sample_edges_a.ge(30)&x.sample_edges_b.ge(30)&x.reference_edges_a.ge(30)]
    p=e[e.sample_previous_positive_a.ge(10)&e.sample_previous_positive_b.ge(10)&e.reference_previous_positive_a.ge(10)]
    r={}
    for name,g,k in [("frequency",x,"rate"),("onset",e,"onset_rate"),("persistence",p,"persistence")]:
        r[name]=dict(sites=len(g),a=rate_metrics(g["reference_"+k+"_a"],g["sample_"+k+"_a"]),
            b=rate_metrics(g["reference_"+k+"_a"],g["sample_"+k+"_b"]),
            mse_gain=zone_gain(g["reference_"+k+"_a"],g["sample_"+k+"_a"],g["sample_"+k+"_b"],g.block) if len(g) else None)
    return r

def summary_phases(d):
    groups={}
    for fam,g in d.groupby("family"):
        vals=[evaluate(v) for _,v in g.groupby(["day_phase","clock_phase"])]
        def stat(a):
            x=np.asarray([v for v in a if v is not None],float)
            return dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max())) if len(x) else None
        r=dict(phases=len(vals))
        for k in ("frequency","onset","joint","persistence"):
            r[k]={f:stat([v.get(k,{}).get(f) for v in vals]) for f in ("sites","spearman","rmse","bias")}
        for k in ("actual_edges","nominal_edges","run_capture","run_capture_twice","zero_sample_at_positive_reference"):
            r[k]=stat([v.get(k) for v in vals])
        groups[fam]=r
    return groups

def run(planroot,root,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(pathlib.Path(planroot)/"station_plan.csv",dtype={"id":str})
    old=pd.read_csv(pathlib.Path(prior)/"dense_reference.csv",dtype={"STATION":str})
    s=json.loads((pathlib.Path(prior)/"summary.json").read_text())
    if s["status"]!="observed_calendar_sampling_limits" or len(p)!=240 or len(old)!=240 or int(old.dense_eligible.sum())!=127:raise ValueError("wrong V0.63 parent")
    paths=sorted(pathlib.Path(root).rglob("hourly.csv.gz"))
    if len(paths)!=4:raise ValueError("four pinned shards")
    d=pd.concat([pd.read_csv(f,usecols=["STATION","slot","time","fog","block","heldout_block"],dtype={"STATION":str}) for f in paths],ignore_index=True)
    for c in ("slot","time"):d[c]=pd.to_datetime(d[c],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or set(d.STATION)-set(p.id) or not d.slot.dt.year.eq(2021).all() or not d.fog.dropna().isin([0,1]).all():raise ValueError("archive keys")
    if (int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=(1152639,9018):raise ValueError("archive counts")
    by={k:v for k,v in d.groupby("STATION")};cal=schedules()
    old=old.set_index("STATION")
    rows=[];full=np.ones(len(HOURS),bool)
    for r in p.to_dict("records"):
        sid=r["id"];g=by.get(sid,d.iloc[:0])
        if len(g) and (not g.block.eq(r["block"]).all() or not g.heldout_block.eq(heldout(r["block"])).all()):raise ValueError("station identity")
        idx=((g.slot-FIRST).dt.total_seconds()/3600).to_numpy()
        if not np.equal(idx,idx.astype(int)).all() or ((idx<0)|(idx>=len(HOURS))).any():raise ValueError("hour lattice")
        y=np.full(len(HOURS),np.nan);t=y.copy()
        y[idx.astype(int)]=g.fog.to_numpy(float);t[idx.astype(int)]=(g.time-FIRST).dt.total_seconds().to_numpy()/60
        a=measure(y,t,full)
        months=sum(np.isfinite(y[HOURS.month==m]).mean()>=.5 for m in range(1,13))
        ok=a["coverage"]>=.7 and months>=10
        if bool(old.loc[sid,"dense_eligible"])!=ok or old.loc[sid,"dense_known"]!=a["known"] or old.loc[sid,"dense_fg"]!=a["fg"]:raise ValueError("V0.63 dense replay")
        bounded=[x for x in positive_runs(y,t) if x["bounded_by_clear"]]
        info=dict(STATION=sid,block=r["block"],heldout=heldout(r["block"]),dense_eligible=bool(ok))
        # Cache reference statistics per day phase; labels never enter calendar choice.
        refs={}
        for (dp,cp,fam),(m,ref) in cal.items():
            if dp not in refs:refs[dp]=measure(y,t,ref)
            a=measure(y,t,m);b=refs[dp]
            hits=[int(m[x["start"]:x["end"]+1].sum()) for x in bounded]
            rows.append(dict(**info,day_phase=dp,clock_phase=cp,family=fam,
                **{"sample_"+k:v for k,v in a.items()},**{"reference_"+k:v for k,v in b.items()},
                bounded_runs=len(hits),captured=sum(n>0 for n in hits),captured_twice=sum(n>=2 for n in hits)))
    q=pd.DataFrame(rows)
    if len(q)!=240*len(cal) or not q.sample_planned.eq(BUDGET).all() or not q.reference_planned.eq(3000).all():raise ValueError("sample identity")
    q.to_csv(out/"site_hybrid_calendar.csv.gz",index=False)
    a=q[q.dense_eligible].copy()
    report=dict(status="equal_budget_hybrid_calendar_diagnostic",source_runs=[48977944829,49065166219],
      planned_sites=240,dense_eligible_sites=int(a.STATION.nunique()),slots=BUDGET,reference_slots=3000,
      calendars=len(cal),primary={},phase_ranges={},paired={})
    for group,v in [("dense_eligible",a),("inherited_heldout",a[a.heldout]),("all_planned",q)]:
        z=v[v.day_phase.eq(0)&v.clock_phase.eq(0)]
        report["primary"][group]={k:evaluate(g) for k,g in z.groupby("family")}
        report["phase_ranges"][group]=summary_phases(v)
    # Primary fixed phase 0,0; all phase ranges remain visible. No best-phase selection.
    z=a[a.day_phase.eq(0)&a.clock_phase.eq(0)]
    for u,v in [("spread6","pairs3"),("pairs3","triplets2"),("pairs3","block6"),
                ("triplets2","block12"),("block6","block24"),("spread6","block24")]:
        report["paired"][u+"__"+v]=paired(z,u,v)
    report["warning"]="Previously inspected 2021 regional observation archive; not a new independent or global result. All alternatives use 1440 nominal slots over fixed 20 candidate days/month; common 3000 reference hours outside candidate days for each day phase. Actual adjacent valid report edges only; clock wrapping may split nominal bursts. No weather or model scores. Reference frequency and transitions conditional on known labels, not annual continuous fog truth. Fixed eligibility and phase sensitivity; no winner chosen on outcomes. Persistence selection requires positive starts in both sample and reference. Bootstrap by inherited geographic block, conditional on fixed observations and calendars. Phase ranges are not confidence intervals. No ecology-ready map."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],sites=report["dense_eligible_sites"],calendars=len(cal),
      primary=report["primary"]["dense_eligible"],phase_ranges=report["phase_ranges"]["dense_eligible"],paired=report["paired"]),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("planroot","root","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.planroot,a.root,a.prior,a.out)
