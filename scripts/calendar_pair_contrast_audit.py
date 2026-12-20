"""V0.68 compare direct pair-difference bands to separate marginal bands.

Calibrate exclusively on 2021 phase 0,0. Apply to existing 2017 phase
tables, retaining previous eligibility. No new biological or weather fit.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.calendar_pair_contrast import calibrate_pairs,contrast,coverage,LEVELS
from kiri.calendar_rank_resolution import pair_data,interval_order,decision_summary,paired_site_bootstrap
from scripts.calendar_rank_resolution_audit import load
from scripts.calendar_sampling_uncertainty_audit import read,eligible
FAMILIES=("triplets2","pairs3","block6")
METRICS=("frequency","onset","joint","persistence")

def evaluate(q,cal,primary):
    q=q.sort_values("STATION").reset_index(drop=True);d=pair_data(q)
    i,j=d["i"],d["j"]
    if q.block.nunique()!=len(q):raise ValueError("target block identity")
    orders={"point":d["point"],"binomial":interval_order(q.binomial_lower,q.binomial_upper,i,j)}
    if q.empirical_lower.notna().all() and q.empirical_upper.notna().all():
        orders["marginal_empirical"]=interval_order(q.empirical_lower,q.empirical_upper,i,j)
    elif q.empirical_lower.notna().any() or q.empirical_upper.notna().any():raise ValueError("partial prior interval")
    r=dict(sites=len(q),models={},paired={},contrast_coverage={})
    for l in LEVELS:
        if not cal["gate"]:continue
        key="pair"+str(int(l*100))
        lo,hi,o=contrast(q.k,q.n,i,j,cal["quantiles"][str(l)])
        orders[key]=o
        r["contrast_coverage"][key]=coverage(q.y,i,j,lo,hi)
    for name,o in orders.items():
        r["models"][name]={"all":decision_summary(o,d["ref"])}
        for k in ("same_zone","same_elevation","zero_sample"):
            r["models"][name][k]=decision_summary(o,d["ref"],d[k])
        for k in ("same_zone","same_elevation"):
            r["models"][name]["different_"+k[5:]]=decision_summary(o,d["ref"],~d[k])
    if primary:
        for a,b in [("marginal_empirical","pair90"),("binomial","pair90"),("marginal_empirical","pair95"),("pair90","pair95")]:
            if a in orders and b in orders:r["paired"][a+"__"+b]=paired_site_bootstrap(q,d,orders[a],orders[b])
    return r

def ranges(vals):
    def stats(v):
        a=np.asarray([x for x in v if x is not None],float)
        return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max())) if len(a) else None
    r={}
    for m in ("point","binomial","marginal_empirical","pair90","pair95"):
        z=[v["models"][m]["all"] for v in vals if m in v["models"]]
        if z:r[m]={f:stats([a[f] for a in z]) for f in ("decision_fraction","reference_distinct_decision_fraction","concordance","correct_per_reference_distinct_pair")}
        z=[v["contrast_coverage"][m] for v in vals if m in v["contrast_coverage"]]
        if z:r[m]["contrast_coverage"]=stats([a["coverage"] for a in z])
    return r

def run(source,parent,calendar,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    src=read(source,"site_hybrid_calendar.csv.gz",240,127,"equal_budget_hybrid_calendar_diagnostic")
    d,s=load(parent,calendar)
    if set(src.STATION)&set(d.STATION):raise ValueError("site overlap")
    a=src[src.day_phase.eq(0)&src.clock_phase.eq(0)]
    report=dict(status="direct_pair_sampling_contrast_transfer",source_runs=[49065751652,49066574602,49066003702],
        source_phase=[0,0],levels=list(LEVELS),groups={})
    for fam in FAMILIES:
        result={}
        for metric in METRICS:
            x=eligible(a[a.family.eq(fam)],metric)
            cal=calibrate_pairs(x.k,x.n,x.y,x.block)
            old=s["groups"][fam][metric]["calibration"]
            if cal["gate"]!=old["gate"] or cal["sites"]!=old["sites"] or cal["blocks"]!=old["blocks"]:
                raise ValueError("source eligibility changed")
            vals=[];p=None
            for (dp,cp),g in d[d.family.eq(fam)&d.metric.eq(metric)].groupby(["day_phase","clock_phase"]):
                first=dp==0 and cp==0
                r=evaluate(g,cal,first);vals.append(r)
                if first:p=r
            result[metric]=dict(calibration=cal,primary=p,phase_ranges=ranges(vals),phases=len(vals))
        report["groups"][fam]=result
    report["warning"]="2021 source-only fixed-phase calibration, 2017 reused disjoint-calendar observed rates. Direct contrasts on arcsine-square-root rate scale use standardized error and max within each unordered distinct geographic block pair; equal block-pair quantiles, not independent pairs or conformal coverage guarantee. Source leave-one-block-out quantile range descriptive. Pair90 primary, pair95 fixed sensitivity, never tune using 2017. Pair decisions require contrast band excluding zero and raw rate sign agreeing; zeros/ties retained. Paired endpoint block bootstrap conditional on frozen bands, no independent-pair inference. Coverage refers to finite reference rate difference, not actual annual fog contrast; no simultaneous guarantee. Rank ranges from marginal bands are NOT inferred from pairwise marginal coverage. Persistence keeps original source support gate. No application to modeled probability rasters or species responses."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for fam,v in report["groups"].items():
        compact[fam]={m:dict(calibration=r["calibration"],primary={k:x["all"] for k,x in r["primary"]["models"].items()} if r["primary"] else None,
          coverage=r["primary"]["contrast_coverage"] if r["primary"] else None,paired=r["primary"]["paired"] if r["primary"] else None,
          phase_ranges=r["phase_ranges"]) for m,r in v.items()}
    print(json.dumps(dict(status=report["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","parent","calendar","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.source,a.parent,a.calendar,a.out)
