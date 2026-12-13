"""V0.66 transfer empirical sampling-error bands from 2021 to 2017.

Use the fixed V0.64/V0.65 phase tables; no annual archive reread, no fit to
2017 and no calibration of modeled fog probabilities. Target is the
observed report rate in the common disjoint reference calendar.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.calendar_sampling_uncertainty import LEVEL,calibrate,calibrated_interval,binomial_interval,interval_stats
from kiri.hybrid_calendar import FAMILIES,DAY_PHASES,CLOCK_PHASES

TARGETS={"frequency":("fg","known","rate",30),
         "onset":("onsets","edges","onset_rate",30),
         "joint":("joint","edges","joint_rate",30),
         "persistence":("joint","previous_positive","persistence",10)}

def read(root,name,n,eligible,status):
    p=pathlib.Path(root)
    j=json.loads((p/"summary.json").read_text())
    if j["status"]!=status:raise ValueError("wrong parent")
    d=pd.read_csv(p/name,dtype={"STATION":str},low_memory=False)
    keys=["STATION","day_phase","clock_phase","family"]
    if d.duplicated(keys).any() or d.STATION.nunique()!=n or len(d)!=n*108 or int(d.loc[d.dense_eligible,"STATION"].nunique())!=eligible:
        raise ValueError("calendar identity")
    if set(d.family)!=set(FAMILIES) or set(d.day_phase)!=set(DAY_PHASES) or set(d.clock_phase)!=set(CLOCK_PHASES) or not d.sample_planned.eq(1440).all() or not d.reference_planned.eq(3000).all():
        raise ValueError("calendar drift")
    return d

def eligible(d,target):
    event,den,rate,m=TARGETS[target]
    z=d[d.dense_eligible&d.sample_known.ge(30)&d.reference_known.ge(30)].copy()
    if target!="frequency":z=z[z.sample_edges.ge(30)&z.reference_edges.ge(30)]
    z=z[z["sample_"+den].ge(m)&z["reference_"+den].ge(m)].copy()
    z["k"]=z["sample_"+event];z["n"]=z["sample_"+den]
    z["reference_k"]=z["reference_"+event];z["reference_n"]=z["reference_"+den]
    z["y"]=z["reference_"+rate]
    if not np.allclose(z.y,z.reference_k/z.reference_n,atol=1e-12,rtol=0):raise ValueError("reference count identity")
    if not np.allclose(z["sample_"+rate],z.k/z.n,atol=1e-12,rtol=0):raise ValueError("sample count identity")
    return z

def check(q,cal):
    z=q.copy();r=dict(sites=len(z),positive_reference_sites=int(z.reference_k.gt(0).sum()),calibration_gate=cal["gate"],methods={})
    if not len(z):return r,z
    z["binomial_lower"],z["binomial_upper"]=binomial_interval(z.k,z.n,LEVEL)
    names=["binomial"]
    if cal["gate"]:
        z["empirical_lower"],z["empirical_upper"]=calibrated_interval(z.k,z.n,cal["q"])
        names.append("empirical")
    for name in names:
        lo=name+"_lower";hi=name+"_upper"
        r["methods"][name]={"all":interval_stats(z.y,z[lo],z[hi],z.block)}
        for key,mask in [("zero_sample",z.k.eq(0)),("positive_sample",z.k.gt(0)),("positive_reference",z.reference_k.gt(0))]:
            g=z[mask]
            r["methods"][name][key]=interval_stats(g.y,g[lo],g[hi],g.block)
        r["methods"][name]["zero_sample_positive_reference"]=interval_stats(z.loc[z.k.eq(0)&z.reference_k.gt(0),"y"],z.loc[z.k.eq(0)&z.reference_k.gt(0),lo],z.loc[z.k.eq(0)&z.reference_k.gt(0),hi],z.loc[z.k.eq(0)&z.reference_k.gt(0),"block"])
        if "elev_class" in z:
            r["methods"][name]["elevation"]={k:interval_stats(g.y,g[lo],g[hi],g.block) for k,g in z.groupby("elev_class")}
    return r,z

def phase_ranges(vals):
    out={}
    for name in ("binomial","empirical"):
        a=[v["methods"][name]["all"] for v in vals if name in v["methods"]]
        if not a:continue
        out[name]={}
        for field in ("sites","coverage","mean_width"):
            x=np.asarray([v[field] for v in a],float)
            out[name][field]=dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max()))
    return out

def run(source,target,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=read(source,"site_hybrid_calendar.csv.gz",240,127,"equal_budget_hybrid_calendar_diagnostic")
    b=read(target,"site_hybrid_calendar_2017.csv.gz",412,80,"independent_year_geometry_hybrid_calendar_2017")
    if set(a.STATION)&set(b.STATION):raise ValueError("site overlap")
    # Geography disjointness established at V0.58 plan freeze; block strings
    # use different origins across source/target, so do not compare strings.
    a0=a[a.day_phase.eq(0)&a.clock_phase.eq(0)]
    report=dict(status="source_calibrated_report_sampling_error_transfer",source_runs=[49065751652,49066003702],
        nominal_level=LEVEL,source_dense_sites=127,target_dense_sites=80,groups={})
    tables=[]
    for fam in FAMILIES:
        r={}
        for metric in TARGETS:
            x=eligible(a0[a0.family.eq(fam)],metric)
            cal=calibrate(x.k,x.n,x.y,x.block,LEVEL) if len(x) else dict(sites=0,blocks=0,level=LEVEL,gate=False,q=None)
            # Source coverage is in-sample and not a validation result.
            src,_=check(x,cal)
            vals=[];primary=None
            for (dp,cp),g in b[b.family.eq(fam)].groupby(["day_phase","clock_phase"]):
                z=eligible(g,metric);v,q=check(z,cal);vals.append(v)
                if dp==0 and cp==0:primary=v
                if len(q):
                    cols=["STATION","block","zone","elev_class","day_phase","clock_phase","family","k","n","reference_k","reference_n","y"]+[k for k in q if k.endswith("_lower") or k.endswith("_upper")]
                    # Save only intended interval columns, not preexisting
                    # sample/reference worst-case bounds.
                    cols=cols[:12]+[k for k in ("binomial_lower","binomial_upper","empirical_lower","empirical_upper") if k in q]
                    tables.append(q[cols].assign(metric=metric))
            r[metric]=dict(calibration=cal,source_in_sample=src,target_primary=primary,target_phase_ranges=phase_ranges(vals))
        report["groups"][fam]=r
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"sampling_error_intervals_2017.csv.gz",index=False)
    report["warning"]="Empirical 90% source error bands for the OBSERVED rate in a disjoint sampled calendar, not confidence intervals for true annual fog probability or model error. Calibrate only 2021 fixed phase 0,0 using arcsin-square-root standardized absolute error and geographic-block maxima, fixed finite-sample order statistic. No formal conformal coverage guarantee under spatial/temporal shift; 2017 coverage explicitly evaluated, source in-sample coverage not validation. Exact iid binomial intervals only a comparator; autocorrelated hourly reports and finite reference sampling violate iid interpretation. Fixed minimum 30 eligible source sites/15 blocks, so persistence may be blocked for short bursts; no relaxation. 2017 labels already used for prior sampling benchmark, new interval diagnostic not prospectively untouched. Eligibility conditional on sample/reference coverage and positive starts for persistence, not all planned sites. Same source q applied across all 18 target phases; phase ranges descriptive. No interval added to actual probability raster or ecological model yet."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={f:{m:dict(calibration=v["calibration"],target_primary={k:v["target_primary"][k] for k in ("sites","positive_reference_sites","calibration_gate")} if v["target_primary"] else None,methods={k:{g:z[g] for g in ("all","zero_sample_positive_reference")} for k,z in v["target_primary"]["methods"].items()} if v["target_primary"] else {},target_phase_ranges=v["target_phase_ranges"]) for m,v in q.items()} for f,q in report["groups"].items()}
    print(json.dumps(dict(status=report["status"],nominal_level=LEVEL,groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","target","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.source,a.target,a.out)
