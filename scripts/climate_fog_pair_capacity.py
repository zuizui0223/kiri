"""V0.69 climate-comparable observed fog contrast capacity on archived 2017 data."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.climate_fog_pair_capacity import GROUPS,CALIPERS,fit_scales,pair_geometry,mask_caliper,capacity
from kiri.calendar_pair_contrast import contrast
from kiri.calendar_rank_resolution import pair_data,decision_summary,interval_order,TOL
from scripts.calendar_rank_resolution_audit import load

METRICS=("frequency","onset","joint")
FAMILY="triplets2"
MODEL_FIELDS={"frequency":{"static":"baseline_full_frequency","temporal":"onset_only_full_frequency"},
 "onset":{"temporal":"onset_only_full_onset_rate"},"joint":{"temporal":"onset_only_full_joint_rate"}}

def read_sites(root):
    p=pathlib.Path(root);s=json.loads((p/"summary.json").read_text())
    if s["status"]!="cross_year_2017_spatial_exposure_transfer":raise ValueError("wrong climate parent")
    a=pd.read_csv(p/"site_predictors_2017.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    b=pd.read_csv(p/"station_exposure_2017.csv.gz",dtype={"STATION":str})
    if len(a)!=412 or len(b)!=412 or a.STATION.duplicated().any() or b.STATION.duplicated().any():raise ValueError("climate denominator")
    fields=sorted({v for m in MODEL_FIELDS.values() for v in m.values()})
    q=a.merge(b[["STATION",*fields]],on="STATION",validate="one_to_one")
    if len(q)!=412 or q.block.duplicated().any() or not np.isfinite(q[fields].to_numpy(float)).all():raise ValueError("site frame")
    return q.sort_values("STATION").reset_index(drop=True)

def summarize_selection(g,d,orders,idx):
    m=np.zeros(len(g["i"]),bool);m[idx]=True
    r=dict(pairs=len(idx),reference_distinct=int((d["ref"][idx]!=0).sum()))
    if len(idx):
        r.update(median_climate_distance=float(np.median(g["climate"][idx])),
            median_distance_km=float(np.median(g["km"][idx])),median_elevation_difference_m=float(np.median(g["height"][idx])),
            median_abs_reference_rate_difference=float(np.median(d["ref_gap"][idx])))
    r["order"]={k:decision_summary(v,d["ref"],m) for k,v in orders.items()}
    return r

def evaluate(q,scales,cal,metric,save):
    q=q.sort_values("STATION").reset_index(drop=True)
    g=pair_geometry(q,scales);d=pair_data(q)
    if not np.array_equal(g["i"],d["i"]) or not np.array_equal(g["j"],d["j"]):raise ValueError("pair alignment")
    i,j=g["i"],g["j"]
    orders={"sample_point":d["point"],
            "marginal_empirical":interval_order(q.empirical_lower,q.empirical_upper,i,j)}
    for level in (.90,.95):
        _,_,o=contrast(q.k,q.n,i,j,cal["quantiles"][str(level)])
        orders["pair"+str(int(level*100))]=o
    for name,f in MODEL_FIELDS[metric].items():
        v=q[f].to_numpy(float);delta=v[i]-v[j]
        orders["model_"+name]=np.where(delta>TOL,1,np.where(delta< -TOL,-1,0))
    r={};tables=[]
    for name,spec in CALIPERS.items():
        m=mask_caliper(g,spec)
        c,idx=capacity(len(q),g,m)
        # Compare maximum-cardinality climate-only matching to matching
        # restricted by sample-only contrast decisions. The reference rate
        # is used solely after selecting pairs.
        x=dict(capacity=c,all_candidate_edges=summarize_selection(g,d,orders,np.flatnonzero(m)),
               climate_only_matching=summarize_selection(g,d,orders,idx),contrast_matchings={})
        for method in ("marginal_empirical","pair95","pair90"):
            cap,chosen=capacity(len(q),g,m&(orders[method]!=0))
            x["contrast_matchings"][method]=dict(capacity=cap,evaluation=summarize_selection(g,d,orders,chosen))
            if save:
                a,b=i[chosen],j[chosen]
                tables.append(pd.DataFrame(dict(caliper=name,selection=method,station_a=q.STATION.to_numpy()[a],
                    station_b=q.STATION.to_numpy()[b],zone_a=q.zone.to_numpy()[a],zone_b=q.zone.to_numpy()[b],
                    climate_distance=g["climate"][chosen],distance_km=g["km"][chosen],elevation_difference_m=g["height"][chosen],
                    sample_rate_a=d["p"][a],sample_rate_b=d["p"][b],reference_rate_a=d["y"][a],reference_rate_b=d["y"][b],
                    selected_direction=orders[method][chosen],reference_direction=d["ref"][chosen])))
        r[name]=x
    return r,tables

def phase_summary(vals):
    def stat(v):
        a=np.asarray([x for x in v if x is not None],float)
        return dict(min=float(a.min()),median=float(np.median(a)),max=float(a.max())) if len(a) else None
    r={}
    for k in CALIPERS:
        r[k]={}
        for method in ("marginal_empirical","pair95","pair90"):
            z=[v[k]["contrast_matchings"][method] for v in vals]
            r[k][method]=dict(disjoint_pairs=stat([v["capacity"]["disjoint_pairs"] for v in z]),
               candidate_edges=stat([v["capacity"]["candidate_edges"] for v in z]),
               concordance=stat([v["evaluation"]["order"][method]["concordance"] for v in z]),
               reversals=stat([v["evaluation"]["order"][method]["reversed"] for v in z]),
               reference_ties=stat([v["evaluation"]["order"][method]["decision_reference_ties"] for v in z]))
    return r

def run(climate,parent,calendar,contrast_root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    sites=read_sites(climate);scales=fit_scales(sites)
    d,meta=load(parent,calendar)
    p=json.loads((pathlib.Path(contrast_root)/"summary.json").read_text())
    if p["status"]!="direct_pair_sampling_contrast_transfer":raise ValueError("wrong V0.68")
    g=pair_geometry(sites,scales)
    report=dict(status="climate_comparable_fog_contrast_capacity",source_runs=[49060015645,49066574602,49066003702,49068012871],
      label_free_plan_sites=len(sites),climate_groups=GROUPS,scales=scales,calipers=CALIPERS,planned_capacity={},metrics={})
    for name,spec in CALIPERS.items():
        report["planned_capacity"][name]=capacity(len(sites),g,mask_caliper(g,spec))[0]
    fields=sites.drop(columns=["block","zone"])
    all_tables=[]
    for metric in METRICS:
        a=d[d.family.eq(FAMILY)&d.metric.eq(metric)].copy()
        chk=a.merge(sites[["STATION","block","zone"]],on="STATION",validate="many_to_one",suffixes=("","_plan"))
        if len(chk)!=len(a) or not chk.block.astype(str).eq(chk.block_plan.astype(str)).all() or not chk.zone.astype(str).eq(chk.zone_plan.astype(str)).all():raise ValueError("calendar geography mismatch")
        q=a.merge(fields,on="STATION",validate="many_to_one")
        if len(q)!=len(a):raise ValueError("missing climate")
        cal=p["groups"][FAMILY][metric]["calibration"]
        if not cal["gate"]:raise ValueError("unexpected source gate")
        vals=[];primary=None
        for (dp,cp),v in q.groupby(["day_phase","clock_phase"],sort=True):
            first=dp==0 and cp==0
            r,t=evaluate(v,scales,cal,metric,first)
            vals.append(r)
            if first:
                primary=r
                all_tables.extend(z.assign(metric=metric) for z in t)
        report["metrics"][metric]=dict(primary=primary,phases=phase_summary(vals),phases_evaluated=len(vals))
    if all_tables:pd.concat(all_tables,ignore_index=True).to_csv(out/"primary_matched_contrasts.csv.gz",index=False)
    report["warning"]="Descriptive reuse of previously inspected 2017 panels. Climate distances are equal-weight groups of standardized V0.61 label-free 1080-hour sampled ERA5 summaries, not full annual climate or local microclimate. Fixed absolute elevation/geographic calipers chosen before this run, not outcome-tuned. Metadata-plan capacity ignores label support; evaluated pairs restricted to original dense eligibility. Max-cardinality/min-cost matching avoids repeated station endpoints within each matching; not independent regions or causal matching. Contrast-informed matching selects on sample rates and frozen 2021 intervals only, never reference rates; reference used for evaluation afterward. Each metric/phase/caliper separately matched, no independent replication across them. Model order is an archived score on a different fixed weather calendar, compared descriptively to reference observed rates, not a calibrated probability for these matched contrasts. No species data or biological effects tested. No threshold selection on 2017 or claim of universal fog niche separation."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for m,v in report["metrics"].items():
        compact[m]={"primary":{k:dict(capacity=x["capacity"],climate_only_matching=x["climate_only_matching"],
          contrast_matchings={j:dict(capacity=z["capacity"],evaluation=z["evaluation"]) for j,z in x["contrast_matchings"].items()}) for k,x in v["primary"].items()},"phases":v["phases"]}
    print(json.dumps(dict(status=report["status"],planned_capacity=report["planned_capacity"],metrics=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("climate","parent","calendar","contrast-root","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.climate,a.parent,a.calendar,a.contrast_root,a.out)
