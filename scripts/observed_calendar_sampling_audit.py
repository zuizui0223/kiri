"""V0.63 quantify observation-calendar limits on spatial fog ranks.

No model scores or new weather. Dense 2021 observation archive is a
reference for report-state frequency, not true continuous fog or global
climatology. Primary comparison uses disjoint unsampled hours.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.observed_calendar_sampling import HOURS,FIRST,schedules,counts,transitions,sample_one
from kiri.fog_persistence import positive_runs
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_bounds import compare_ranks
from scripts.satellite_station_panel import heldout
from kiri.exposure_climate_cv import zone_gain

PRIMARY=["sparse192:d0_u0","sparse384:u0","window1080:d0","spread1080:u0","all_year_6h:u0","window1440:original","cluster192:d0"]

def finite_ratio(a,b):return float(a/b) if b else None

def summarize(q):
    r=dict(sites=len(q),sample_slots=int(q.sample_planned.sum()),sample_known=int(q.sample_known.sum()),sample_fog=int(q.sample_fg.sum()),
      complement_known=int(q.complement_known.sum()),sample_edges=int(q.sample_edges.sum()),sample_previous_fog=int(q.sample_previous_positive.sum()),
      bounded_runs=int(q.bounded_runs.sum()),captured_runs=int(q.runs_captured.sum()),captured_twice=int(q.runs_two_reports.sum()))
    r["label_coverage"]=finite_ratio(r["sample_known"],r["sample_slots"])
    r["run_capture"]=finite_ratio(r["captured_runs"],r["bounded_runs"])
    r["run_capture_twice"]=finite_ratio(r["captured_twice"],r["bounded_runs"])
    # Main site eligibility is defined by dense observation coverage, not FG.
    v=q[q.sample_known.ge(30)&q.complement_known.ge(30)].copy()
    r["frequency_sites"]=len(v);r["frequency_positive_reference_sites"]=int(v.complement_fg.gt(0).sum())
    r["zero_sample_at_positive_reference_sites"]=int((v.complement_fg.gt(0)&v.sample_fg.eq(0)).sum())
    r["zero_sample_fraction_at_positive_reference_sites"]=finite_ratio(r["zero_sample_at_positive_reference_sites"],r["frequency_positive_reference_sites"])
    r["frequency_vs_disjoint"]=rate_metrics(v.complement_rate,v.sample_rate)
    r["frequency_vs_dense"]=rate_metrics(v.dense_rate,v.sample_rate)
    hi=v[v.sample_coverage.ge(.7)]
    r["frequency_high_sample_coverage"]=rate_metrics(hi.complement_rate,hi.sample_rate)
    e=q[q.sample_edges.ge(30)&q.complement_edges.ge(30)]
    r["onset_vs_disjoint"]=rate_metrics(e.complement_onset_rate,e.sample_onset_rate)
    r["joint_vs_disjoint"]=rate_metrics(e.complement_joint_rate,e.sample_joint_rate)
    p=e[e.sample_previous_positive.ge(10)&e.complement_previous_positive.ge(10)]
    r["persistence_vs_disjoint"]=rate_metrics(p.complement_persistence,p.sample_persistence)
    if len(v):
        # Both sets' rates are bounded conditional on planned sampled and
        # unsampled hours separately. This compares TWO calendar populations,
        # not sharp bounds for true annual frequency.
        x=v.assign(score_lower=v.sample_lower,score_upper=v.sample_upper,
                   observed_lower=v.complement_lower,observed_upper=v.complement_upper)
        r["separate_calendar_bound_order"]=compare_ranks(x)
    return r

def paired_compare(q,a,b):
    x=q[q.calendar.eq(a)].copy();y=q[q.calendar.eq(b)].copy()
    fields=["STATION","block","sample_known","complement_known","sample_rate","complement_rate","dense_rate"]
    z=x[fields].merge(y[fields],on=["STATION","block"],validate="one_to_one",suffixes=("_a","_b"))
    z=z[z.sample_known_a.ge(30)&z.sample_known_b.ge(30)&z.complement_known_a.ge(30)&z.complement_known_b.ge(30)]
    if not np.allclose(z.dense_rate_a,z.dense_rate_b,rtol=0,atol=1e-12):raise ValueError("reference drift")
    # Common dense annual known-report target for paired design comparisons.
    # It includes sample labels, so is nested; disjoint scores separate.
    z["gain"]=(z.sample_rate_a-z.dense_rate_a)**2-(z.sample_rate_b-z.dense_rate_b)**2
    if len(z):
        boot=zone_gain(z.dense_rate_a,z.sample_rate_a,z.sample_rate_b,z.block)
    else:boot=None
    return dict(sites=len(z),a=a,b=b,dense_nested_gain=boot,
        a_vs_dense=rate_metrics(z.dense_rate_a,z.sample_rate_a),
        b_vs_dense=rate_metrics(z.dense_rate_b,z.sample_rate_b),
        a_vs_disjoint=rate_metrics(z.complement_rate_a,z.sample_rate_a),
        b_vs_disjoint=rate_metrics(z.complement_rate_b,z.sample_rate_b))

def phase_summary(rows):
    out={}
    for fam,g in rows.groupby("family"):
        r=[]
        for _,v in g.groupby("calendar"):
            x=summarize(v)
            r.append(x)
        def stat(values):
            a=np.asarray([x for x in values if x is not None],float)
            return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max())) if len(a) else None
        out[fam]=dict(phases=len(r),frequency_sites=stat([x["frequency_sites"] for x in r]),
           frequency_rho_disjoint=stat([x["frequency_vs_disjoint"].get("spearman") for x in r]),
           frequency_rmse_disjoint=stat([x["frequency_vs_disjoint"].get("rmse") for x in r]),
           zero_sample_positive_fraction=stat([x["zero_sample_fraction_at_positive_reference_sites"] for x in r]),
           run_capture=stat([x["run_capture"] for x in r]),
           persistence_sites=stat([x["persistence_vs_disjoint"]["sites"] for x in r]))
    return out

def run(planroot,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(pathlib.Path(planroot)/"station_plan.csv",dtype={"id":str})
    if len(p)!=240 or p.id.duplicated().any():raise ValueError("wrong station plan")
    paths=sorted(pathlib.Path(root).rglob("hourly.csv.gz"))
    if len(paths)!=4:raise ValueError("four pinned shards required")
    cols=["STATION","slot","time","fog","block","heldout_block"]
    d=pd.concat([pd.read_csv(f,usecols=cols,dtype={"STATION":str}) for f in paths],ignore_index=True)
    for c in ("slot","time"):d[c]=pd.to_datetime(d[c],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or set(d.STATION)-set(p.id) or not d.slot.dt.year.eq(2021).all() or not d.fog.dropna().isin([0,1]).all():raise ValueError("archive identity")
    if (int(d.fog.notna().sum()),int(d.fog.eq(1).sum()))!=(1152639,9018):raise ValueError("wrong label counts")
    by={k:v for k,v in d.groupby("STATION")};cal=schedules()
    rows=[];dense=[];full=np.ones(8760,bool)
    for r in p.to_dict("records"):
        sid=r["id"];g=by.get(sid,d.iloc[:0])
        if len(g) and (not g.block.eq(r["block"]).all() or not g.heldout_block.eq(heldout(r["block"])).all()):raise ValueError("block identity")
        idx=((g.slot-FIRST).dt.total_seconds()/3600).to_numpy()
        if not np.equal(idx,idx.astype(int)).all() or ((idx<0)|(idx>=8760)).any():raise ValueError("hour lattice")
        y=np.full(8760,np.nan);t=y.copy()
        y[idx.astype(int)]=g.fog.to_numpy(float);t[idx.astype(int)]=(g.time-FIRST).dt.total_seconds().to_numpy()/60
        a=counts(y,full);e=transitions(y,t,full)
        months=sum(np.isfinite(y[HOURS.month==m]).mean()>=.5 for m in range(1,13))
        ok=a["coverage"]>=.7 and months>=10
        bounded=[x for x in positive_runs(y,t) if x["bounded_by_clear"]]
        info=dict(STATION=sid,block=r["block"],heldout=heldout(r["block"]),elevation_m=float(r["elevation_m"]),
          dense_eligible=bool(ok),months_ge50=int(months),**{"dense_"+k:v for k,v in a.items()},**{"dense_"+k:v for k,v in e.items()})
        dense.append(info)
        for name,(family,phase,m) in cal.items():
            rows.append(dict(**info,calendar=name,family=family,phase=phase,**sample_one(y,t,m,bounded)))
    q=pd.DataFrame(rows);s=pd.DataFrame(dense)
    if len(s)!=240 or s.dense_known.sum()!=1152639 or s.dense_fg.sum()!=9018:raise ValueError("dense denominator replay")
    q.to_csv(out/"site_calendar_sampling.csv.gz",index=False);s.to_csv(out/"dense_reference.csv",index=False)
    # Primary annual coverage gate fixed before thinning; retain all planned
    # stations in separate support audit and do not drop unknown hours.
    a=q[q.dense_eligible].copy()
    report=dict(status="observed_calendar_sampling_limits",source_run=48977944829,
       planned_sites=len(s),dense_eligible_sites=int(s.dense_eligible.sum()),
       dense_eligible_positive_sites=int((s.dense_eligible&s.dense_fg.gt(0)).sum()),calendars=len(cal),
       dense_gate=">=70% known hourly labels and >=10 months with >=50% known",
       groups={},paired_equal_budget_and_larger_calendar={},phases={})
    for k,v in [("dense_eligible",a),("all_planned",q),("dense_eligible_heldout",a[a.heldout])]:
        report["groups"][k]={name:summarize(v[v.calendar.eq(name)]) for name in PRIMARY}
        report["phases"][k]=phase_summary(v)
    for x,y in [("sparse192:d0_u0","cluster192:d0"),("sparse192:d0_u0","window1080:d0"),
                ("window1080:d0","spread1080:u0"),("sparse192:d0_u0","sparse384:u0")]:
        report["paired_equal_budget_and_larger_calendar"][x+"__"+y]=paired_compare(a,x,y)
    report["warning"]="Previously inspected 2021 regional 240-site archive, not independent-year or global verification. Fixed thinning calendars selected without outcomes. Reference is dense KNOWN routine report rate, not true annual fog hours; missing labels remain unknown. Main disjoint complement comparison avoids shared observations but different calendars may target different seasonal/hour mixtures. Nested dense rate used only for paired same-target design comparison and may favor larger samples. Adjacent actual-time transitions require both sampled or both unsampled endpoints; 6h and alternating-hour schedules have no hourly transitions. Bounded-run capture conditions on known clear-bracketed runs, not continuous fog episodes. Calendar phase ranges descriptive, not independent replications or confidence intervals. No model tuning, no covariate release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={g:{k:{f:v[f] for f in ("sites","frequency_sites","frequency_vs_disjoint","frequency_vs_dense","zero_sample_fraction_at_positive_reference_sites","run_capture","onset_vs_disjoint","persistence_vs_disjoint")} for k,v in x.items()} for g,x in report["groups"].items()}
    print(json.dumps(dict(status=report["status"],dense_eligible_sites=report["dense_eligible_sites"],dense_eligible_positive_sites=report["dense_eligible_positive_sites"],groups=compact,phases=report["phases"]["dense_eligible"],paired=report["paired_equal_budget_and_larger_calendar"]),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("planroot","root","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.planroot,a.root,a.out)
