"""Evaluate exact V0.40 models and V0.44 environmental-support definitions
on the fresh 2019 outside-region panel. No fitting to 2019 labels."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.support_replay import check_scaler
from scripts.weather_only_transfer import load,REQ,predict
from scripts.geographic_augmentation import combine
from scripts.environmental_support_audit import station_blocks,assess
from kiri.environmental_support import fit_scaler,embed,block_distances,thresholds
from scripts.external_profile_benchmark import counts
from scripts.weather_calibrate import metrics
from kiri.probability_diagnostics import calibration_diagnostics
KEYS=["STATION","slot"]
def run(regional,globaltrain,trainplan,parent,support,panel,surface,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);support=pathlib.Path(support);panel=pathlib.Path(panel)
    p=json.loads((panel/"plan.json").read_text());fitplan=json.loads(pathlib.Path(trainplan).read_text())
    if p["year"]!=2019 or fitplan["year"]!=2024:raise ValueError("wrong source year")
    a,g=load(regional,2024),load(globaltrain,2024)
    forbidden={str(x["id"]) for x in fitplan["sites"]}
    a,g,combined,_=combine(a,g[~g.STATION.isin(forbidden)].copy())
    combined=station_blocks(combined);a=combined[combined.training_source.eq("regional")].copy()
    q=station_blocks(load(surface,2019))
    if set(q.STATION)&(set(combined.STATION)|forbidden) or set(q.support_block)&set(p["excluded_fit_blocks"]):raise ValueError("training overlap")
    labels=pd.read_csv(panel/"labelled.csv.gz",dtype={"STATION":str});labels.slot=pd.to_datetime(labels.slot,utc=True)
    joined=q[KEYS+["fog"]].merge(labels[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_parent"))
    if not joined.fog.eq(joined.fog_parent).all():raise ValueError("label replay")
    frozen=json.loads((parent/"summary.json").read_text());ref=json.loads((support/"summary.json").read_text())
    bundle=joblib.load(parent/"models.joblib")
    old=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    old.slot=pd.to_datetime(old.slot,utc=True)
    old=station_blocks(old)
    od=pd.read_csv(support/"row_support.csv.gz",dtype={"STATION":str});od.slot=pd.to_datetime(od.slot,utc=True)
    report=dict(status="new_2019_frozen_environment_support_validation",model_source=49012734327,support_source=49040704549,
        planned_station_slots=len(p["sites"])*len(p["schedule"]),observed_labelled_rows=len(labels),weather_supported_parent_rows=len(q),
        regimes={})
    predictions=[];stations=[]
    for regime in ("day","night","twilight"):
        rr=frozen["regimes"][regime];prev=float(rr["reference_train_prevalence"])
        te=q[q.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
        report["regimes"][regime]={}
        for scope,source in [("regional",a),("augmented",combined)]:
            models={k:v for k,v in bundle["models"][regime].items() if k.startswith(scope+"_")}
            if not models:continue
            r0=ref["regimes"][regime][scope]
            tr=source[source.nominal_illumination.eq(regime)&source.split.eq("train")].dropna(subset=REQ)
            ca=source[source.nominal_illumination.eq(regime)&source.split.eq("cal")].dropna(subset=REQ)
            if len(tr)!=r0["train_rows"] or len(ca)!=r0["calibration_rows"]:raise ValueError("frozen training count mismatch")
            pars=r0["scaler"]
            print(json.dumps(dict(status="scaler_replay",scope=scope,**check_scaler(fit_scaler(tr),pars))),flush=True)
            x=embed(tr,pars);dc=block_distances(x,tr.support_block,embed(ca,pars),ca.support_block);cuts=thresholds(dc)
            if not all(np.isclose(cuts[k],r0["thresholds"][k],rtol=1e-9,atol=1e-10) for k in cuts):raise ValueError("frozen threshold mismatch")
            cuts=r0["thresholds"]
            # Replay on deterministic historical rows to detect version/feature drift.
            replay=old[old.diagnostic_regime.eq(regime)].sort_values(KEYS).iloc[::97].copy()
            dr=block_distances(x,tr.support_block,embed(replay,pars),replay.support_block)
            match=replay[KEYS].merge(od[od.scope.eq(scope)&od.diagnostic_regime.eq(regime)][KEYS+["distance"]],on=KEYS,how="left",validate="one_to_one")
            if not np.allclose(dr,match.distance,rtol=1e-8,atol=1e-10):raise ValueError("support replay mismatch")
            z=te.copy();z["distance"]=block_distances(x,tr.support_block,embed(z,pars),z.support_block) if len(z) else np.array([])
            rec=dict(counts=counts(z),cut_q95=cuts["q95"],replayed_rows=len(replay),models={})
            report["regimes"][regime][scope]=rec
            for name,obj in models.items():
                oldp=predict(obj,replay)
                if not np.allclose(oldp,replay["p_"+name],rtol=1e-8,atol=1e-10):raise ValueError("frozen model replay mismatch "+name)
                if not len(z):continue
                col="p_"+name;z[col]=predict(obj,z)
                # Primary cutoff is unchanged; no test-dependent threshold.
                main,ss=assess(z,col,prev,cuts["q95"])
                groups={}
                for key,g in [("high500",z[z.ELEVATION.ge(500)]),("high1500",z[z.ELEVATION.ge(1500)]),
                     ("low500",z[z.ELEVATION.lt(500)]),("explicit_code",z[z.weather_code_available.eq(True)])]:
                    if len(g):groups[key]=assess(g,col,prev,cuts["q95"])[0]
                rec["models"][name]=dict(primary=main,subgroups=groups)
                stations.append(ss.assign(regime=regime,scope=scope,model=name))
            if len(z):predictions.append(z[KEYS+["fog","ELEVATION","support_block","distance"]+["p_"+k for k in models]].assign(regime=regime,scope=scope,supported=z.distance.le(cuts["q95"])))
    if predictions:pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    if stations:pd.concat(stations,ignore_index=True).to_csv(out/"station_support.csv.gz",index=False)
    report["warning"]="Fresh 2019 station labels, disjoint training station IDs and 2-degree blocks; not independent of ERA5 assimilation. Metadata sampling is not area-representative. Support-selected estimates must report coverage and positive coverage; constant fallback is diagnostic, not a physical fog prediction. No annual frequency, canopy or 90m certification."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for regime,scopes in report["regimes"].items():
        compact[regime]={}
        for scope,v in scopes.items():
            compact[regime][scope]={}
            for m,u in v["models"].items():
                compact[regime][scope][m]={}
                for key,r in [("all",u["primary"]),*u["subgroups"].items()]:
                    compact[regime][scope][m][key]=dict(coverage=r["coverage"],positive_coverage=r["positive_coverage"],
                       positive_loss_outside=r["rejected_share_of_positive_row_loss"],
                       groups={k:dict(counts=z["counts"],bss=z.get("metrics",{}).get("brier_skill"),auc=z.get("metrics",{}).get("roc_auc"),
                                     passes_label_gate=z["passes_label_gate"]) for k,z in r["groups"].items()})
    print(json.dumps(dict(status=report["status"],labelled=len(labels),surface=len(q),regimes=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","trainplan","parent","support","panel","surface","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.trainplan,a.parent,a.support,a.panel,a.surface,a.out)
