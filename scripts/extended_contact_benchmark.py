"""V0.56: train a point-height score using original and newly recovered fields."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scripts.weather_only_transfer import load,fit,predict,REQ
from scripts.geographic_augmentation import combine,low_complexity_fit
from scripts.environmental_support_audit import station_blocks
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.height_aligned_weather import select
from scripts.weather_calibrate import metrics
from kiri.height_routes import AT_HEIGHT,route
from kiri.extended_contact import integrate,POINT,KEYS
from kiri.transfer_decomposition import auc_parts
from kiri.probability_diagnostics import calibration_diagnostics
def read(p):
    d=pd.read_csv(p,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d
def plan(regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,g=load(regional,2024),load(globaltrain,2024)
    ids={str(x["id"]) for x in json.loads(pathlib.Path(trainplan).read_text())["sites"]}
    _,_,both,_=combine(a,g[~g.STATION.isin(ids)].copy())
    q=select(station_blocks(both))
    tr=q[q.split.eq("train")];ca=q[q.split.eq("cal")]
    if (len(tr),int(tr.fog.sum()),len(ca),int(ca.fog.sum()))!=(10713,135,5553,98):raise ValueError("frozen train counts")
    q["old_route"]=route(q)
    d=q[q.old_route.eq("unresolved_height")].copy()
    q.to_csv(out/"training.csv.gz",index=False);d.to_csv(out/"requests.csv.gz",index=False)
    r=dict(status="fixed_2024_upper_height_requests",requests=len(d),slots=int(d.slot.nunique()),
        roles={k:counts(v) for k,v in d.groupby("split")},original_direct={k:counts(v) for k,v in q[q.old_route.eq("height_bracketed")].groupby("split")})
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if d.slot.nunique()<2:raise ValueError("insufficient extension request times")
def stat(q,cols,prev):
    r=dict(counts=counts(q),gate=enough(q,30),models={},paired={})
    if not len(q):return r
    for k in cols:
        if not q[k].between(0,1).all():raise ValueError("invalid score "+k)
        r["models"][k]=dict(metrics=metrics(q.fog,q[k],prev),calibration=calibration_diagnostics(q.fog,q[k]),ranking=auc_parts(q,k,"STATION"))
    if r["gate"]:
        for k in cols[1:]:
            r["paired"][cols[0]+"__"+k]={g:paired_delta(q,cols[0],k,g) for g in ("day","STATION","support_block")}
    return r
def physics(q):
    r=dict(counts=counts(q),scores={},threshold001={})
    if not len(q):return r
    z=q.copy()
    for k in POINT:
        # Monotone bounded transformation ONLY for AUC, never a probability.
        z["_rank"]=z[k]/(1.+z[k])
        r["scores"][k]=auc_parts(z,"_rank","STATION")
    for n,g in [("fog",z[z.fog.eq(1)]),("nonfog",z[z.fog.eq(0)])]:
        r["threshold001"][n]=dict(n=len(g),above=int(g.point_lwc_g_m3.ge(.01).sum()))
    r["stations"]=[dict(STATION=str(k),n=len(g),fog=int(g.fog.sum()),fog_ge001=int((g.fog.eq(1)&g.point_lwc_g_m3.ge(.01)).sum()),nonfog_ge001=int((g.fog.eq(0)&g.point_lwc_g_m3.ge(.01)).sum())) for k,g in z.groupby("STATION")]
    return r
def run(planroot,root,oldmodels,mountain,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    planroot=pathlib.Path(planroot);oldmodels=pathlib.Path(oldmodels);mountain=pathlib.Path(mountain)
    t=read(planroot/"training.csv.gz");req=read(planroot/"requests.csv.gz")
    if not t.slot.dt.year.eq(2024).all() or not t.split.isin(["train","cal"]).all() or t.groupby("day").split.nunique().max()>1:raise ValueError("training roles")
    if not req.old_route.eq("unresolved_height").all() or not set(zip(req.STATION,req.slot))==set(zip(t.loc[t.old_route.eq("unresolved_height"),"STATION"],t.loc[t.old_route.eq("unresolved_height"),"slot"])):raise ValueError("request identity")
    paths=sorted(pathlib.Path(root).rglob("mountain_height_pairs.csv.gz"))
    if len(paths)!=2:raise ValueError("two extension shards required")
    x=pd.concat([read(p) for p in paths],ignore_index=True)
    if not x.old_route.eq("unresolved_height").all() or not set(zip(x.STATION,x.slot))<=set(zip(req.STATION,req.slot)):raise ValueError("unplanned extension")
    # Parent may already have an old_route field; integrate owns it.
    tr=integrate(t.drop(columns=["old_route"]),x)
    for role,g in req.groupby("split"):
        matched=g[KEYS].merge(x[KEYS],on=KEYS,validate="one_to_one")
        if len(matched)<.8*len(g):raise ValueError("extension role coverage")
    train=tr[tr.split.eq("train")&tr.point_source.ne("unresolved")].copy()
    cal=tr[tr.split.eq("cal")&tr.point_source.ne("unresolved")].copy()
    p0=json.loads((oldmodels/"summary.json").read_text())
    if p0["status"]!="exploratory_height_aligned_station_visibility":raise ValueError("old model provenance")
    test=read(oldmodels/"predictions.csv.gz")
    test=test[test.panel.eq("mountain2019")].copy()
    if len(test)!=13864 or int(test.fog.sum())!=200 or test.duplicated(KEYS).any() or set(test.STATION)&set(t.STATION):raise ValueError("test panel")
    e=read(mountain/"height_support_rows.csv.gz")
    if len(e)!=2485 or not e.slot.dt.year.eq(2019).all():raise ValueError("mountain support parent")
    te=integrate(test,e)
    recovered=te[te.point_source.eq("recovered_upper36")]
    if len(recovered)!=171 or int(recovered.fog.sum())!=58:raise ValueError("recovered support replay")
    report=dict(status="blocked_training_support",roles={k:{s:counts(v) for s,v in g.groupby("point_source")} for k,g in tr.groupby("split")},
        train=counts(train),calibration=counts(cal),test_support={k:counts(v) for k,v in te.groupby("point_source")},
        recovered_physical_diagnostic=physics(recovered))
    if not enough(train,30) or not enough(cal,15):
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False));return
    # Same physical point features; no surface or elevation-offset predictors.
    models={"hgb":fit(train,cal,POINT),"logistic":low_complexity_fit(train,cal,POINT)}
    report["status"]="exploratory_extended_point_height_models"
    direct=te[te.point_source.ne("unresolved")].copy()
    # Match the V0.40 common REGIONAL training reference, not pooled prevalence.
    prev=float(t.loc[t.split.eq("train")&t.training_source.eq("regional"),"fog"].mean())
    for k,obj in models.items():direct["p_new_"+k]=predict(obj,direct)
    cols=["p_frozen_full","p_new_hgb","p_new_logistic"]
    report["evaluation"]={}
    for k,g in [("all_direct",direct),("old_direct",direct[direct.point_source.eq("original_lower18")]),
        ("recovered",direct[direct.point_source.eq("recovered_upper36")]),("direct_high1500",direct[direct.ELEVATION.ge(1500)])]:
        extra=["p_contact_core"] if k=="old_direct" else []
        report["evaluation"][k]=stat(g,cols+extra,prev)
    # Old contact classifier only compared where its original training
    # definition was actually supported. Recovered scores use newly trained model.
    z=te.merge(direct[KEYS+["p_new_hgb","p_new_logistic"]],on=KEYS,how="left",validate="one_to_one")
    z["p_diagnostic_routed"]=z.p_new_hgb.fillna(z.p_frozen_full)
    report["diagnostic_routing"]={k:stat(g,["p_frozen_full","p_diagnostic_routed"],prev) for k,g in
       [("all",z),("high1500",z[z.ELEVATION.ge(1500)])]}
    report["warning"]="Point fields at original direct heights reuse the archived lower18 values; additional upper36 fields queried only where old route unresolved. No extrapolation or changed gap threshold. V0.54 demonstrated equality on overlapping profiles. Fit/cal only on 2024, 2019 mountain panel already inspected, recovered observations only four sites, do not treat rows as independent confirmation. Missing heights remain unknown. Diagnostic full-model fallback is not a released probability. No true LWC calibration, global or 90m probability claim."
    z.to_csv(out/"predictions.csv.gz",index=False);tr.to_csv(out/"training_support.csv.gz",index=False)
    joblib.dump(dict(status="exploratory_point_height_models",models=models,features=POINT),out/"point_models.joblib")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact=lambda r:dict(counts=r["counts"],gate=r["gate"],models={k:dict(metrics=v["metrics"],ranking=v["ranking"]) for k,v in r["models"].items()},paired=r["paired"])
    print(json.dumps(dict(status=report["status"],roles=report["roles"],train=report["train"],calibration=report["calibration"],test_support=report["test_support"],recovered_physics=report["recovered_physical_diagnostic"],
        evaluation={k:compact(v) for k,v in report["evaluation"].items()},routing={k:compact(v) for k,v in report["diagnostic_routing"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for m,fields in [("plan",["regional","globaltrain","trainplan","out"]),("run",["planroot","root","oldmodels","mountain","out"])]:
        a=sub.add_parser(m)
        for k in fields:a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
