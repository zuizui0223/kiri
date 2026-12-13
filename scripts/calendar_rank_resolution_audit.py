"""V0.67: evaluate spatial order resolution of transferred sampling bands."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.calendar_rank_resolution import pair_data,interval_order,rank_bounds,decision_summary,paired_site_bootstrap
from kiri.calendar_sampling_uncertainty import binomial_interval,calibrated_interval
from scripts.calendar_sampling_uncertainty_audit import read,eligible,TARGETS
from kiri.hybrid_calendar import FAMILIES

KEYS=["STATION","family","day_phase","clock_phase","metric"]
GAPS={"frequency":(.001,.0025,.005,.01,.02),
      "onset":(.0005,.001,.0025,.005,.01),
      "joint":(.001,.0025,.005,.01,.02),
      "persistence":(.025,.05,.1,.2,.3)}

def load(root,calendar):
    p=pathlib.Path(root);s=json.loads((p/"summary.json").read_text())
    if s["status"]!="source_calibrated_report_sampling_error_transfer":raise ValueError("wrong V0.66")
    d=pd.read_csv(p/"sampling_error_intervals_2017.csv.gz",dtype={"STATION":str,"block":str},low_memory=False)
    if d.duplicated(KEYS).any():raise ValueError("duplicate interval rows")
    target=read(calendar,"site_hybrid_calendar_2017.csv.gz",412,80,"independent_year_geometry_hybrid_calendar_2017")
    expected=[]
    for f in FAMILIES:
        for m in TARGETS:
            q=eligible(target[target.family.eq(f)],m)
            if len(q):expected.append(q.assign(metric=m))
    q=pd.concat(expected,ignore_index=True)
    if len(d)!=len(q):raise ValueError("interval denominator")
    z=d.merge(q[KEYS+["k","n","reference_k","reference_n","y"]],on=KEYS,validate="one_to_one",suffixes=("","_old"))
    if len(z)!=len(d):raise ValueError("interval key mismatch")
    for k in ("k","n","reference_k","reference_n","y"):
        if not np.allclose(z[k],z[k+"_old"],rtol=0,atol=1e-12):raise ValueError("interval target replay")
    return d,s

def evaluate(q,cal,metric,primary):
    q=q.sort_values("STATION").reset_index(drop=True);d=pair_data(q)
    if len(q.block.unique())!=len(q):raise ValueError("expected one station per block")
    lo,hi=binomial_interval(q.k,q.n)
    if not np.allclose(lo,q.binomial_lower,rtol=0,atol=1e-12) or not np.allclose(hi,q.binomial_upper,rtol=0,atol=1e-12):raise ValueError("binomial replay")
    bands={"binomial":(lo,hi)}
    if cal["gate"]:
        lo,hi=calibrated_interval(q.k,q.n,cal["q"])
        if not np.allclose(lo,q.empirical_lower,rtol=0,atol=1e-12) or not np.allclose(hi,q.empirical_upper,rtol=0,atol=1e-12):raise ValueError("empirical replay")
        bands["empirical"]=(lo,hi)
    elif q.empirical_lower.notna().any() or q.empirical_upper.notna().any():raise ValueError("unsupported interval")
    decisions={"point":d["point"]}
    for name,(lo,hi) in bands.items():
        decisions[name]=interval_order(lo,hi,d["i"],d["j"])
        a,b=rank_bounds(lo,hi);q[name+"_rank_lower"]=a;q[name+"_rank_upper"]=b
    ref_min=q.y.rank(method="min").to_numpy()
    ref_max=q.y.rank(method="max").to_numpy()
    report=dict(sites=len(q),models={},paired={},gap_diagnostics={})
    for name,order in decisions.items():
        r={"all":decision_summary(order,d["ref"])}
        for key in ("same_zone","same_elevation","zero_sample"):
            r[key]=decision_summary(order,d["ref"],d[key])
        for key in ("same_zone","same_elevation"):
            r["different_"+key[5:]]=decision_summary(order,d["ref"],~d[key])
        r["reference_gap_sensitivity"]={str(g):decision_summary(order,d["ref"],d["ref_gap"]>=g) for g in GAPS[metric]}
        if name in bands:
            a=q[name+"_rank_lower"].to_numpy();b=q[name+"_rank_upper"].to_numpy()
            r["rank_ranges"]=dict(median_width=float(np.median(b-a+1)),mean_width=float(np.mean(b-a+1)),
                fraction_width_le_quartile=float(np.mean((b-a+1)<=len(q)/4)),
                reference_rank_overlap=float(np.mean((b>=ref_min)&(a<=ref_max))))
        report["models"][name]=r
    # Fixed effect-size abstention thresholds, not fitted to 2017.
    report["gap_diagnostics"]={str(g):decision_summary(np.where(d["point_gap"]>=g,d["point"],0),d["ref"]) for g in GAPS[metric]}
    if primary and "empirical" in decisions:
        for a,b in [("point","empirical"),("binomial","empirical")]:
            report["paired"][a+"__"+b]=paired_site_bootstrap(q,d,decisions[a],decisions[b])
    return report,q

def ranges(vals):
    r={}
    for method in ("point","binomial","empirical"):
        a=[v["models"][method] for v in vals if method in v["models"]]
        if not a:continue
        def stat(x):
            z=np.array([v for v in x if v is not None],float)
            return dict(min=float(z.min()),median=float(np.median(z)),max=float(z.max())) if len(z) else None
        r[method]={k:stat([v["all"][k] for v in a]) for k in ("decision_fraction","reference_distinct_decision_fraction","concordance","correct_per_reference_distinct_pair")}
        if method!="point":
            r[method]["median_rank_width"]=stat([v["rank_ranges"]["median_width"] for v in a])
    return r

def run(parent,calendar,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d,s=load(parent,calendar)
    report=dict(status="descriptive_sampling_band_spatial_order_resolution",source_run=49066574602,groups={})
    tables=[]
    for f in FAMILIES:
        result={}
        for metric in TARGETS:
            cal=s["groups"][f][metric]["calibration"]
            vals=[];primary=None
            for (dp,cp),g in d[d.family.eq(f)&d.metric.eq(metric)].groupby(["day_phase","clock_phase"]):
                first=dp==0 and cp==0
                r,q=evaluate(g,cal,metric,first)
                vals.append(r)
                if first:primary=r
                tables.append(q[KEYS+["block","zone","elev_class","k","n","y"]+[c for c in q if c.endswith("_rank_lower") or c.endswith("_rank_upper")]])
            result[metric]=dict(calibration_gate=cal["gate"],primary=primary,phases=ranges(vals),phases_evaluated=len(vals))
        report["groups"][f]=result
    pd.concat(tables,ignore_index=True).to_csv(out/"station_rank_ranges.csv.gz",index=False)
    report["warning"]="2017 reused held-out calendar observations, V0.66 intervals frozen from 2021; descriptive, not new confirmatory data. Non-overlap of marginal empirical or binomial intervals is an abstention rule, not a simultaneous 90% guarantee for pair contrasts or rank. Reference ties retained separately; accuracy among selected distinct pairs must be read together with decision yield. Rank ranges assume all supplied bounds hold jointly; empirical overlap checked against finite observed reference ranks, not true annual order. Fixed point-gap thresholds are descriptive, not tuned. Whole-block bootstrap reweights pair endpoints, conditional on observed calendars and frozen intervals; no independent-pair binomial inference. Only primary phase intervals bootstrapped; phase ranges are not CIs. No species response, causal claim or raster uncertainty validation."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for f,vals in report["groups"].items():
        compact[f]={m:dict(gate=v["calibration_gate"],primary={name:dict(all=x["all"],rank_ranges=x.get("rank_ranges")) for name,x in v["primary"]["models"].items()} if v["primary"] else None,phases=v["phases"],paired=v["primary"]["paired"] if v["primary"] else None) for m,v in vals.items()}
    print(json.dumps(dict(status=report["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","calendar","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.parent,a.calendar,a.out)
