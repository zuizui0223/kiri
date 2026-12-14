"""ML-v0.2: test exact V0.48 serialized models on archived 2019 panels.

No training, tuning, model selection or new weather acquisition here.
2019 outcomes of earlier HGB models were inspected; this is a new-panel
evaluation for the fixed residual model, not an untouched project holdout.
"""
import argparse,json,pathlib
import joblib
import numpy as np
import pandas as pd
import scipy,sklearn,xgboost as xgb
from scripts.physics_ml_residual import (
    PROXY,MODELS,prepare,supported,predict_all,assess,auc_delta)
from scripts.weather_only_transfer import load
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.satellite_subgrid_audit import solar_regime
from scripts.fresh_global_calendar import schedule,blocks,KEYS
from scripts.geographic_augmentation import outside

def read_panel(root,surface,fit_ids,fit_blocks):
    root=pathlib.Path(root)
    plan=json.loads((root/"plan.json").read_text())
    if plan["year"]!=2019 or not pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True)).equals(schedule()):
        raise ValueError("unexpected archived 2019 schedule")
    planned={str(v["id"]) for v in plan["sites"]}
    bad_planned=planned&fit_ids
    y=pd.read_csv(root/"labelled.csv.gz",dtype={"STATION":str},low_memory=False)
    y.slot=pd.to_datetime(y.slot,utc=True,errors="raise")
    if y.duplicated(KEYS).any() or not y.slot.isin(schedule()).all() or not y.fog.isin([0,1]).all():
        raise ValueError("bad historical labels")
    if set(y.STATION)-planned:raise ValueError("unplanned labels")
    y["day"]=y.slot.dt.strftime("%Y-%m-%d")
    y["nominal_illumination"]=solar_regime(y)
    d=prepare(load(surface,2019))
    if not d.slot.isin(schedule()).all() or set(d.STATION)-planned:
        raise ValueError("wrong weather panel")
    chk=d[KEYS+["fog","nominal_illumination"]].merge(y[KEYS+["fog","nominal_illumination"]],on=KEYS,
        how="left",validate="one_to_one",suffixes=("","_observed"))
    if not chk.fog.eq(chk.fog_observed).all() or not chk.nominal_illumination.eq(chk.nominal_illumination_observed).all():
        raise ValueError("weather-label mismatch")
    bad_y=y.STATION.isin(fit_ids)|~outside(y)|pd.Series(blocks(y.LONGITUDE,y.LATITUDE),index=y.index).isin(fit_blocks)
    bad_d=d.STATION.isin(fit_ids)|~outside(d)|pd.Series(blocks(d.LONGITUDE,d.LATITUDE),index=d.index).isin(fit_blocks)
    bad_sites=bad_planned|set(y.loc[bad_y,"STATION"])|set(d.loc[bad_d,"STATION"])
    removed=dict(sites=len(bad_sites),labels=int(y.STATION.isin(bad_sites).sum()),matched=int(d.STATION.isin(bad_sites).sum()))
    return d[~d.STATION.isin(bad_sites)].copy(),y[~y.STATION.isin(bad_sites)].copy(),planned-bad_sites,removed

def run(parent,trainplan,regional,globaltrain,main_panel,main_surface,mountain_panel,mountain_surface,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent)
    spec=json.loads((parent/"summary.json").read_text())
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or spec["source_runs"]!=[48977007071,48959971143,48979996982]:
        raise ValueError("wrong parent benchmark")
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["versions"]!=versions:raise ValueError("serialized model runtime mismatch")
    frozen=joblib.load(parent/"models.joblib")
    trplan=json.loads(pathlib.Path(trainplan).read_text())
    if trplan["year"]!=2024:raise ValueError("wrong training plan")
    # Conservative exclusions include every source training row, including
    # rows excluded by the actual fit protocol, not only fitted stations.
    fit=pd.concat([load(regional,2024),load(globaltrain,2024)],ignore_index=True)
    fit_ids={str(v["id"]) for v in trplan["sites"]}|set(fit.STATION)
    fit_blocks=set(blocks(fit.LONGITUDE,fit.LATITUDE))
    main,y0,p0,removed0=read_panel(main_panel,main_surface,fit_ids,fit_blocks)
    mtn,y1,p1,removed1=read_panel(mountain_panel,mountain_surface,fit_ids,fit_blocks)
    overlap=set(zip(y0.STATION,y0.slot))&set(zip(y1.STATION,y1.slot))
    report=dict(status="frozen_ml_2019_transfer",parent_run=49044492743,
        panel_runs=[49042745373,49042924387],versions=versions,
        shared_planned_sites=len(p0&p1),shared_labelled_station_slots=len(overlap),
        geography_exclusions={"main":removed0,"elevation_stratified":removed1},
        warning="2019 already inspected for earlier HGB, not untouched project validation; no fit or model selection on 2019 here. High-elevation panel may overlap main panel. Station visibility not actual liquid occupancy or land-area climatology.",
        panels={})
    # Expose the original pre-existing contrasts without rerunning their fits.
    for regime,reg in spec["regimes"].items():
        for scope,sc in reg["scopes"].items():
            for panel,pn in sc["panels"].items():
                print(json.dumps(dict(parent_regime=regime,parent_scope=scope,parent_panel=panel,
                    paired=pn.get("paired",{})),allow_nan=False),flush=True)
    pred=[]
    for name,d,labels in [("main_global",main,y0),("elevation_stratified",mtn,y1)]:
        panel=dict(labelled=counts(labels),matched=counts(d),regimes={})
        report["panels"][name]=panel
        for regime in ("day","night"):
            nominal=labels[labels.nominal_illumination.eq(regime)]
            q=supported(d[d.nominal_illumination.eq(regime)])
            coverage=len(q)/len(nominal) if len(nominal) else 0.
            rr=dict(nominal=counts(nominal),supported=counts(q),coverage=coverage,scopes={})
            panel["regimes"][regime]=rr
            if regime not in frozen or coverage<.8 or not enough(q,30):
                rr["status"]="blocked_external_support";continue
            rr["status"]="evaluated_frozen_models"
            prev=spec["regimes"][regime]["reference_prevalence"]
            q["native_cell_time"]=q.era5_native_lat.astype(str)+":"+q.era5_native_lon.astype(str)+":"+q.slot.astype(str)
            for scope,bundle in frozen[regime].items():
                v=q.copy()
                for k,p in predict_all(bundle,v).items():v["p_"+k]=p
                groups={"all":v,"elevation_ge500":v[v.ELEVATION.ge(500)],
                    "elevation_ge1500":v[v.ELEVATION.ge(1500)],
                    "direct_height":v[v.era5_lwc_at_2m.notna()]}
                ss=dict(groups={k:assess(z,prev) for k,z in groups.items()},paired={})
                for group,z in groups.items():
                    if group=="direct_height" or not enough(z,30):continue
                    ss["paired"][group]={}
                    for a,b in [("xgb","xgb_offset"),("hgb","xgb_offset"),("physics_calibrated","xgb_offset")]:
                        ss["paired"][group][a+"__"+b]={k:dict(
                            brier=paired_delta(z,"p_"+a,"p_"+b,k,draws=400),
                            auc=auc_delta(z,"p_"+a,"p_"+b,k))
                            for k in ("STATION","day","transfer_block")}
                rr["scopes"][scope]=ss
                pred.append(v[KEYS+["day","fog","ELEVATION","transfer_block",PROXY,
                    "era5_lwc_at_2m"]+["p_"+k for k in MODELS]].assign(panel=name,regime=regime,scope=scope))
                compact={k:dict(counts=z["counts"],gate=z["passes_label_gate"],
                    raw=z.get("raw_physics_proxy"),
                    models={m:dict(auc=w["metrics"].get("roc_auc"),ap=w["metrics"].get("average_precision"),
                        bss=w["metrics"].get("brier_skill"),station_rank=w["station_rank"],
                        within_cell=w.get("within_native_cell_time",{}).get("within_auc"))
                        for m,w in z["models"].items()}) for k,z in ss["groups"].items()}
                print(json.dumps(dict(panel=name,regime=regime,scope=scope,coverage=coverage,groups=compact),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if pred:pd.concat(pred,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","trainplan","regional","globaltrain","main-panel","main-surface","mountain-panel","mountain-surface","out"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
