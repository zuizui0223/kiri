"""V0.51: compare physically height-aligned predictors within supported routes.

Same night train/cal labels and dates as V0.40; no fitting on 2019/2023.
The routes describe native model support, not identified fog mechanisms.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.height_routes import AT_HEIGHT,CONTEXT,SURFACE,route,usable_features
from kiri.probability_diagnostics import calibration_diagnostics
from scripts.weather_only_transfer import load,fit,predict,SETS,REQ
from scripts.geographic_augmentation import combine
from scripts.environmental_support_audit import station_blocks
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
KEYS=["STATION","slot"]
ROUTES={
    "height_bracketed":{"route_full":SETS["full_weather"],"contact_core":AT_HEIGHT,"contact_context":CONTEXT},
    "below_lowest_center":{"route_full":SETS["full_weather"],"surface_proxy":SURFACE}}
def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d
def select(d):
    q=d[d.nominal_illumination.eq("night")].dropna(subset=REQ).copy()
    if q.duplicated(KEYS).any():raise ValueError("duplicate station-time")
    q["height_route"]=route(q)
    return q
def summarize(q,cols,prev,pairs=()):
    r=dict(counts=counts(q),passes_label_gate=enough(q,30),models={},paired={})
    if not len(q):return r
    for col in cols:
        if not q[col].between(0,1).all():raise ValueError("invalid prediction "+col)
        r["models"][col]=dict(metrics=metrics(q.fog,q[col],prev),
            calibration=calibration_diagnostics(q.fog,q[col]))
    if r["passes_label_gate"]:
        for a,b in pairs:
            r["paired"][a+"__"+b]={g:paired_delta(q,a,b,g) for g in ("day","STATION","support_block")}
    return r
def groups(q):
    return {"all":q,"high500":q[q.ELEVATION.ge(500)],
        "high1500":q[q.ELEVATION.ge(1500)],
        "low500":q[q.ELEVATION.lt(500)],
        "above_lowest_center_ge300m":q[q.era5_lowest_height_offset_m.le(-300)]}
def replay(q,v,obj):
    if v.duplicated(KEYS).any():raise ValueError("duplicate archived prediction")
    m=q[KEYS+["fog"]].merge(v[KEYS+["fog","p_augmented_hgb"]],
        on=KEYS,how="left",validate="one_to_one",suffixes=("","_old"))
    p=predict(obj,q)
    if not m.fog.eq(m.fog_old).all() or not np.allclose(p,m.p_augmented_hgb,rtol=0,atol=1e-10):
        raise ValueError("frozen model/label replay mismatch")
    return p
def run(regional,globaltrain,trainplan,parent,mountain,mountain_eval,fresh,fresh_eval,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent)
    a,g=load(regional,2024),load(globaltrain,2024)
    ids={str(x["id"]) for x in json.loads(pathlib.Path(trainplan).read_text())["sites"]}
    _,_,both,_=combine(a,g[~g.STATION.isin(ids)].copy())
    both=station_blocks(both);train=select(both)
    tr=train[train.split.eq("train")];ca=train[train.split.eq("cal")]
    if (len(tr),int(tr.fog.sum()),len(ca),int(ca.fog.sum()))!=(10713,135,5553,98):
        raise ValueError("changed frozen augmented night training panel")
    summary=json.loads((parent/"summary.json").read_text())
    if summary["status"]!="exploratory_geographic_augmentation_complexity_factorial":raise ValueError("parent identity")
    prev=float(summary["regimes"]["night"]["reference_train_prevalence"])
    base=joblib.load(parent/"models.joblib")["models"]["night"]["augmented_hgb"]
    archived=station_blocks(read(parent/"predictions.csv.gz"))
    outside=archived[archived.diagnostic_panel.eq("outside_region_2023")&archived.diagnostic_regime.eq("night")].copy()
    if "nominal_illumination" not in outside:outside["nominal_illumination"]=outside.diagnostic_regime
    m=station_blocks(load(mountain,2019));f=station_blocks(load(fresh,2019))
    mv=read(pathlib.Path(mountain_eval)/"predictions.csv.gz");mv=mv[mv.scope.eq("augmented")&mv.regime.eq("night")]
    fv=read(pathlib.Path(fresh_eval)/"predictions.csv.gz");fv=fv[fv.scope.eq("augmented")&fv.diagnostic_regime.eq("night")]
    panels=[("mountain2019",select(m),mv,13864,200),
            ("fresh2019",select(f),fv,17169,159),
            ("outside2023",select(outside),outside,6188,62)]
    models={};report=dict(status="exploratory_height_aligned_station_visibility",source_runs=[49012734327,49044272015,49044065986],
        train=counts(tr),calibration=counts(ca),routes={},panels={})
    for key,fs in ROUTES.items():
        t=tr[tr.height_route.eq(key)];c=ca[ca.height_route.eq(key)]
        rr=dict(train=counts(t),calibration=counts(c),status="blocked_route_label_support")
        report["routes"][key]=rr
        print(json.dumps(dict(status="route_training_support",route=key,train=rr["train"],calibration=rr["calibration"])),flush=True)
        if not enough(t,30) or not enough(c,15):continue
        models[key]={};rr["feature_audit"]={}
        for name,cols in fs.items():
            used,dropped,finite=usable_features(t,cols)
            audit=dict(requested=cols,used=used,all_missing_train=dropped,train_finite_counts=finite)
            rr["feature_audit"][name]=audit
            print(json.dumps(dict(status="route_feature_support",route=key,model=name,**audit)),flush=True)
            models[key][name]=fit(t,c,used)
        rr.update(status="fit_cal_2024_only",features={name:obj["features"] for name,obj in models[key].items()})
    rows=[]
    for name,q,v,n,k in panels:
        if len(q)!=n or int(q.fog.sum())!=k or set(q.STATION)&(set(train.STATION)|ids):
            raise ValueError("wrong evaluation panel "+name)
        q["p_frozen_full"]=replay(q,v,base)
        q["p_routed_full"]=q.p_frozen_full
        q["p_routed_aligned"]=q.p_frozen_full
        q["active_expert"]=False
        r=dict(route_counts={k:counts(w) for k,w in q.groupby("height_route")},route_comparisons={})
        report["panels"][name]=r
        for key,objs in models.items():
            mask=q.height_route.eq(key);z=q[mask].copy()
            if not len(z):continue
            cols=["p_frozen_full"]
            for n0,obj in objs.items():
                col="p_"+n0;z[col]=predict(obj,z);q.loc[mask,col]=z[col];cols.append(col)
            aligned="p_contact_context" if key=="height_bracketed" else "p_surface_proxy"
            q.loc[mask,"p_routed_full"]=z.p_route_full
            q.loc[mask,"p_routed_aligned"]=z[aligned]
            q.loc[mask,"active_expert"]=True
            contrasts=[("p_frozen_full","p_route_full"),("p_route_full",aligned),("p_frozen_full",aligned)]
            r["route_comparisons"][key]={g:summarize(w,cols,prev,contrasts) for g,w in groups(z).items()}
        r["expert_coverage"]=float(q.active_expert.mean())
        r["positive_expert_coverage"]=float(q.loc[q.fog.eq(1),"active_expert"].mean())
        cols=["p_frozen_full","p_routed_full","p_routed_aligned"]
        contrasts=[(cols[0],cols[1]),(cols[1],cols[2]),(cols[0],cols[2])]
        r["whole_panel"]={g:summarize(w,cols,prev,contrasts) for g,w in groups(q).items()}
        rows.append(q.assign(panel=name))
    pd.concat(rows,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    joblib.dump(dict(status="exploratory_route_experts_only",models=models),out/"route_experts.joblib")
    report["warning"]="Previously examined 2019/2023 panels; model comparison is exploratory. Training split fixed in 2024. No observed fog-type labels: a bracketed height does not imply cloud interception; below-lowest is an unresolved local profile. Expert routes may be blocked by positive support; frozen baseline used diagnostically on remaining rows, not a validated fallback. Direct feature values are coarse-model interpolations, not measured local atmosphere. Structurally all-missing training features are excluded before binning, never based on test data. No new threshold tuning, map release, annual hours or 90m skill."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    def compact(g):
        return {k:dict(counts=v["counts"],gate=v["passes_label_gate"],
            metrics={m:{s:a["metrics"].get(s) for s in ("roc_auc","brier_skill","mean_probability","prevalence")} for m,a in v["models"].items()}) for k,v in g.items()}
    print(json.dumps(dict(status=report["status"],routes=report["routes"],panels={k:dict(
        expert_coverage=v["expert_coverage"],positive_expert_coverage=v["positive_expert_coverage"],
        route_counts=v["route_counts"],whole_panel=compact(v["whole_panel"]),
        route_comparisons={r:compact(w) for r,w in v["route_comparisons"].items()}) for k,v in report["panels"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","trainplan","parent","mountain","mountain_eval","fresh","fresh_eval","out"):
        p.add_argument("--"+k.replace("_","-"),required=True)
    a=p.parse_args();run(**vars(a))
