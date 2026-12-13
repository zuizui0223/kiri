"""Fresh 2019 validation of frozen V0.40 models and V0.44 support definition.
Never learn from 2019 labels. Keep unsupported rows in the denominator.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,sklearn,scipy
from kiri.environmental_support import embed,block_distances,fit_scaler,thresholds
from kiri.support_replay import check_scaler
from scripts.environmental_support_audit import assess,station_blocks
from scripts.weather_only_transfer import load,predict,REQ
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough
from scripts.fresh_global_calendar import YEAR,schedule,prior_keys,blocks,outside,KEYS

VERSIONS={"sklearn":"1.9.1","numpy":"2.4.6","pandas":"3.1.2","scipy":"1.17.1","joblib":"1.6.0"}
def assert_versions():
    actual=dict(sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,joblib=joblib.__version__)
    if actual!=VERSIONS:raise ValueError("frozen V0.40 runtime mismatch "+str(actual))
def run(regional,globaltrain,regionalplan,parent,support,panel,surface,out):
    assert_versions()
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);support=pathlib.Path(support);panel=pathlib.Path(panel)
    p0=json.loads((parent/"summary.json").read_text());s0=json.loads((support/"summary.json").read_text());plan=json.loads((panel/"plan.json").read_text())
    if p0["status"]!="exploratory_geographic_augmentation_complexity_factorial" or s0["status"]!="exploratory_training_only_environmental_support_audit" or plan["year"]!=YEAR:raise ValueError("wrong pinned provenance")
    original=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    original.slot=pd.to_datetime(original.slot,utc=True,errors="raise")
    ids,banned_blocks=prior_keys(regionalplan,globaltrain,parent/"predictions.csv.gz")
    if set(x["id"] for x in plan["sites"])&ids or set(x["block"] for x in plan["sites"])&banned_blocks:raise ValueError("plan leaks prior stations/blocks")
    labels=pd.read_csv(panel/"labelled.csv.gz",dtype={"STATION":str},low_memory=False)
    labels.slot=pd.to_datetime(labels.slot,utc=True,errors="raise")
    if labels.duplicated(KEYS).any() or not labels.slot.isin(schedule()).all() or not labels.fog.isin([0,1]).all():raise ValueError("invalid calendar labels")
    d=load(surface,YEAR)
    if set(d.STATION)&ids or set(blocks(d.LONGITUDE,d.LATITUDE))&banned_blocks or not outside(d.LONGITUDE,d.LATITUDE).all():raise ValueError("test geographic overlap")
    chk=d[KEYS+["fog"]].merge(labels[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_parent"))
    if not chk.fog.eq(chk.fog_parent).all():raise ValueError("label mismatch")
    d=station_blocks(d)
    a,g=load(regional,2024),load(globaltrain,2024)
    trainplan=json.loads(pathlib.Path(regionalplan).read_text())
    g=g[~g.STATION.isin({str(x["id"]) for x in trainplan["sites"]})].copy()
    _,_,combined,_=combine(a,g);combined=station_blocks(combined)
    a=combined[combined.training_source.eq("regional")]
    bundle=joblib.load(parent/"models.joblib")["models"]
    report=dict(status="fresh_2019_geographic_support_validation",year=YEAR,
        source_model_run=49012734327,source_support_run=49040704549,labelled=counts(labels),matched=counts(d),regimes={})
    rows=[];station_rows=[]
    for regime in ("day","night","twilight"):
        nominal=labels[labels.illumination.eq(regime)]
        q=d[d.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
        if not set(zip(q.STATION,q.slot))<=set(zip(nominal.STATION,nominal.slot)):raise ValueError("illumination mismatch")
        rr=dict(nominal=counts(nominal),matched=counts(q),row_coverage=len(q)/len(nominal) if len(nominal) else None,scopes={})
        report["regimes"][regime]=rr
        for scope,source in [("regional",a),("augmented",combined)]:
            if scope not in s0["regimes"][regime]:continue
            spec=s0["regimes"][regime][scope]
            tr=source[source.nominal_illumination.eq(regime)&source.split.eq("train")].dropna(subset=REQ)
            ca=source[source.nominal_illumination.eq(regime)&source.split.eq("cal")].dropna(subset=REQ)
            if len(tr)!=spec["train_rows"] or len(ca)!=spec["calibration_rows"]:raise ValueError("training support mismatch")
            params=spec["scaler"]
            replay_scaler=check_scaler(fit_scaler(tr),params)
            print(json.dumps(dict(status="scaler_replay",regime=regime,scope=scope,**replay_scaler)),flush=True)
            x=embed(tr,params)
            dc=block_distances(x,tr.support_block,embed(ca,params),ca.support_block)
            cuts=thresholds(dc)
            if not np.allclose([cuts[k] for k in ("q90","q95","q99")],[spec["thresholds"][k] for k in ("q90","q95","q99")],rtol=0,atol=1e-10):raise ValueError("support threshold replay mismatch")
            models=[n for n in bundle[regime] if n.startswith(scope+"_")]
            rec=dict(status="blocked_external_support",cut_q95=spec["thresholds"]["q95"],scaler_replay=replay_scaler,models={})
            rr["scopes"][scope]=rec
            if not enough(q,30) or not len(nominal) or len(q)<.8*len(nominal):continue
            v=q.copy()
            v["distance"]=block_distances(x,tr.support_block,embed(v,params),v.support_block)
            rec["status"]="evaluated_frozen_support"
            prev=float(p0["regimes"][regime]["reference_train_prevalence"])
            for model in models:
                obj=bundle[regime][model];col="p_"+model
                # Replay original saved probabilities on a fixed first 256 rows,
                # no re-fitting and no use of previous outcomes.
                replay=original[original.diagnostic_regime.eq(regime)].sort_values(KEYS).head(256)
                if not np.allclose(predict(obj,replay),replay[col],rtol=0,atol=1e-10):raise ValueError("model replay mismatch "+model)
                v[col]=predict(obj,v)
                result,ss=assess(v,col,prev,spec["thresholds"]["q95"])
                rec["models"][model]=result
                station_rows.append(ss.assign(regime=regime,scope=scope,model=model))
            rows.append(v.assign(scope=scope,diagnostic_regime=regime))
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    if station_rows:pd.concat(station_rows,ignore_index=True).to_csv(out/"station_support.csv.gz",index=False)
    report["warning"]="Fresh 2019 outside-region calendar records; no fitting or threshold selection on these outcomes. Prior V0.40/V0.44 site IDs and 2-degree blocks excluded. Regional station aliases outside metadata tolerance are unverified. Labels reproduce historical visibility decoder, not true droplet absence. Primary is night augmented HGB, q95 threshold; all other models/regimes descriptive. Supported subset requires original minimum label gate; fallback is illustrative, not a valid missing-probability fill. Station/calendar target, not land-area climatology or validated 90m exposure."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for regime,r in report["regimes"].items():
        compact[regime]={"nominal":r["nominal"],"matched":r["matched"],"coverage":r["row_coverage"],"scopes":{}}
        for scope,v in r["scopes"].items():
            compact[regime]["scopes"][scope]={"status":v["status"],"cut_q95":v["cut_q95"],"models":{}}
            for model,z in v["models"].items():
                compact[regime]["scopes"][scope]["models"][model]={"support_coverage":z["coverage"],"positive_coverage":z["positive_coverage"],"rejected_loss_share":z["rejected_share_of_positive_row_loss"],"groups":{k:{"counts":m["counts"],"gate":m["passes_label_gate"],"bss":m.get("metrics",{}).get("brier_skill"),"auc":m.get("metrics",{}).get("roc_auc")} for k,m in z["groups"].items()},"fallback_gain":z["fallback_gain"]}
    print(json.dumps(dict(status=report["status"],regimes=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","regionalplan","parent","support","panel","surface","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.regionalplan,a.parent,a.support,a.panel,a.surface,a.out)
