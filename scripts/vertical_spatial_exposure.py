"""V0.62 spatial value of direct-height fields on archived 2018 mountain panel."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.vertical_exposure_audit import match_labels,summarize_sites,spatial_cv,POINT,SCORES,MODELS,KEYS
from kiri.temporal_exposure import rho,rate_metrics
from kiri.exposure_bounds import compare_ranks

def read(path):
    q=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    if not q.slot.dt.year.eq(2018).all():raise ValueError("wrong year")
    return q

def support(q,s):
    n=len(q);known=q.fog.notna();com=q.common
    r=dict(sites=len(s),planned=n,geometry_matched_labels=int(known.sum()),positive=int(q.fog.eq(1).sum()),
      direct_rows=int(q.supported.sum()),common_rows=int(com.sum()),common_positive=int(q.loc[com,"fog"].sum()),
      direct_fraction=float(q.supported.mean()),known_fraction=float(known.mean()),
      positive_direct_fraction=float(q.loc[com,"fog"].sum()/q.fog.sum()) if q.fog.sum() else None,
      sites_zero_direct=int(s.supported.eq(0).sum()),sites_zero_labels=int(s.known.eq(0).sum()),
      sites_ge90_direct=int(s.support_fraction.ge(.9).sum()),
      median_missing_score_width=float((1-s.support_fraction).median()),groups={},bounds={})
    for name in SCORES:
        x=s.assign(score_lower=s[name+"_lower"],score_upper=s[name+"_upper"])
        r["bounds"][name]=compare_ranks(x)
    for name,g in [("common_ge30",s[s.common.ge(30)]),
                   ("common_ge30_direct_ge90",s[s.common.ge(30)&s.support_fraction.ge(.9)]),
                   ("common_ge30_supported_label_ge80",s[s.common.ge(30)&s.supported_label_fraction.ge(.8)])]:
        t=dict(sites=len(g),positive_sites=int(g.common_fg.gt(0).sum()),zones=int(g.zone.nunique()),physical_ranks={},probability_metrics={})
        for f in POINT+SCORES:
            t["physical_ranks"][f]=dict(matched=rho(g.observed_common_frequency,g[f+"_common_mean"]),
                full_supported_vs_matched=rho(g.observed_common_frequency,g[f+"_full_supported_mean"]))
        for f in SCORES:
            t["probability_metrics"][f]=dict(matched=rate_metrics(g.observed_common_frequency,g[f+"_common_mean"]),
                full_supported_vs_matched=rate_metrics(g.observed_common_frequency,g[f+"_full_supported_mean"]))
        r["groups"][name]=t
    return r

def run(parent,out):
    parent=pathlib.Path(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=json.loads((parent/"summary.json").read_text())
    if s["status"]!="frozen_2018_mountain_point_validation":raise ValueError("wrong parent")
    d=read(parent/"all_height_scores.csv.gz")
    o=read(parent/"report_validation.csv.gz")
    if len(d)!=67210 or d.duplicated(KEYS+["query_kind"]).any() or len(o)!=19352 or int(o.fog.sum())!=338:raise ValueError("archive denominator")
    md=d[d.query_kind.eq("metadata")].copy()
    if "fog" in md or len(md)!=42441 or md.STATION.nunique()!=243 or int(md.p_hgb.notna().sum())!=12588:raise ValueError("metadata identity")
    if md.duplicated(KEYS).any() or o.duplicated(KEYS).any():raise ValueError("duplicate archive")
    if not md.groupby("STATION").block.nunique().eq(1).all():raise ValueError("block drift")
    report=dict(status="descriptive_vertical_spatial_exposure_audit",source_run=49059532334,
                predictor_sets=MODELS,geometry_sensitivity={})
    tables=[];preds=[]
    for tol in (1,10):
        q=match_labels(md,o,tol);t=summarize_sites(q)
        if len(t)!=243 or t.block.duplicated().any():raise ValueError("site denominator")
        r=dict(report_keys_in_metadata=int(q.report_present.sum()),report_geometry_matches=int(q.geometry_ok.sum()),
            geometry_matched_direct_report_count=int((q.geometry_ok&q.report_direct).sum()),
            metadata_report_support_disagreements=int((q.geometry_ok&q.report_direct.ne(q.supported)).sum()),
            all=support(q,t),elevation={},cv={})
        for name,mask in [("low500",t.ELEVATION.lt(500)),("mid500",t.ELEVATION.ge(500)&t.ELEVATION.lt(1500)),("high1500",t.ELEVATION.ge(1500))]:
            a=t[mask];b=q[q.STATION.isin(a.STATION)];r["elevation"][name]=support(b,a)
        for name,mask in [("common_ge30",t.common.ge(30)),
                          ("common_ge30_supported_label_ge80",t.common.ge(30)&t.supported_label_fraction.ge(.8))]:
            a=t[mask].copy();v,z=spatial_cv(a);r["cv"][name]=v
            if v["gate"]:
                z["observed"]=z.observed_common_frequency
                preds.append(z[["STATION","zone","observed"]+[x for x in z if x.startswith("pred_")]].assign(tolerance_m=tol,group=name))
        tables.append(t.assign(tolerance_m=tol))
        report["geometry_sensitivity"][str(tol)]=r
    pd.concat(tables,ignore_index=True).to_csv(out/"station_vertical_exposure.csv.gz",index=False)
    if preds:pd.concat(preds,ignore_index=True).to_csv(out/"out_of_zone_predictions.csv.gz",index=False)
    report["warning"]="2018 archived labels already inspected; new spatial target diagnostic, no untouched confirmation. Primary metadata vs actual report native cell match, <=.03deg coordinates, <=1m elevation; 10m sensitivity. Known labels do not imply supported model height. No interpolating unsupported scores, retain 243 stations and all fixed night slots. Point RH/cloud/LWC averages conditional on physical bracket; no measured cloud water or fog deposition. Rank comparisons on same known supported slots and full supported score vs known supported label. Missing-score bounds conditional on supplied scores, not confidence intervals. Crossfit compares fixed geometry+target-height RH summaries, then cloud and liquid, then probability; does NOT control full surface climate or establish independent biological signal. Label-free supported-slot predictors, fixed ridge alpha10, leave entire geographic zone out and minimum site support. No annual hours, fine-grid or global layer release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:{"all":v["all"],"elevation":{g:{a:z[a] for a in ("sites","planned","direct_rows","common_rows","common_positive","sites_zero_direct","groups")} for g,z in v["elevation"].items()},"cv":v["cv"]} for k,v in report["geometry_sensitivity"].items()}
    print(json.dumps(dict(status=report["status"],geometry_sensitivity=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.parent,a.out)
