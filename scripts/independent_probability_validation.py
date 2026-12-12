"""Independent 2020 calendar evaluation of saved 2024 models, no refitting.

All scores conditional on known labels and common sensor/model support.
The selected stations/calendar are not a representative land-area sample.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,sklearn,scipy
from scripts.satellite_station_panel import heldout
from scripts.probability_calendar_panel import schedule
from scripts.satellite_increment import merge_pairs,WEATHER,T,D
from scripts.dense_spectral_challenge import supported,sets_for,predict
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.probability_diagnostics import calibration_diagnostics,reliability

KEYS=["STATION","slot"]
def load(path):
    d=pd.read_csv(path,dtype={"STATION":str});d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2020).all() or not d.slot.isin(schedule()).all():raise ValueError("wrong calendar keys")
    if not d.split.eq("test").all() or not d.block.map(heldout).all():raise ValueError("wrong holdout")
    return d
def validate_labels(d,parent):
    q=d[KEYS+["fog"]].merge(parent[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_parent"))
    if q.fog_parent.isna().any() or not q.fog.eq(q.fog_parent).all():raise ValueError("collocation not from frozen label panel")
def run(panel,train_plan,frozen,surface,satellite,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    panel=pathlib.Path(panel);frozen=pathlib.Path(frozen)
    plan=json.loads((panel/"plan.json").read_text());fit_plan=json.loads(pathlib.Path(train_plan).read_text())
    if plan["year"]!=2020 or fit_plan["year"]!=2024:raise ValueError("wrong source inventories")
    if not pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True)).equals(schedule()):raise ValueError("calendar changed")
    ids={str(r["id"]) for r in plan["sites"]};fit_ids={str(r["id"]) for r in fit_plan["sites"]}
    if ids&fit_ids:raise ValueError("training station overlap")
    all_obs=load(panel/"scheduled.csv.gz");labels=load(panel/"labelled.csv.gz")
    if set(all_obs.STATION)-ids or not labels.fog.isin([0,1]).all():raise ValueError("bad panel labels")
    known=all_obs[all_obs.fog.isin([0,1])]
    if len(known)!=len(labels):raise ValueError("inconsistent full observed denominator")
    validate_labels(labels,known)
    d=merge_pairs(surface,satellite)
    validate_labels(d,labels)
    for f in set(WEATHER+T+D):d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    fit=json.loads((frozen/"summary.json").read_text())
    if fit["source_run"]!=48977007071:raise ValueError("wrong fit source")
    versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__)
    if fit["versions"]!=versions:raise ValueError("frozen model runtime version mismatch")
    bundle=joblib.load(frozen/"frozen_probability_models.joblib")
    if bundle["versions"]!=versions or bundle["source_run"]!=fit["source_run"]:raise ValueError("model provenance mismatch")
    report=dict(status="independent_calendar_station_probability_evaluation",year=2020,source_calendar_run=48979462267,
        source_model_run=48979462267,planned_station_slots=len(ids)*len(schedule()),available_station_slots=len(all_obs),
        unknown_label_slots=int(all_obs.fog.isna().sum()),labelled=counts(labels),surface_matched=counts(d),
        satellite_matched_rows=int(d.fog_sat.notna().sum()),visible_rows=int(d.sat_seen.eq(True).sum()),regimes={})
    predictions=[];bins=[]
    for regime in ("day","night"):
        parent=labels[labels.illumination.eq(regime)]
        # Require agreement with nominal illumination so the support denominator
        # is unambiguous; actual scan time is still used in features.
        te=supported(d,regime,True)
        row=dict(status="blocked_external_support",nominal_labels=counts(parent),supported=counts(te),
                 row_support_fraction=len(te)/len(parent) if len(parent) else None)
        report["regimes"][regime]=row
        if regime not in bundle["models"] or not enough(te,30) or not len(parent) or len(te)<.8*len(parent):continue
        models=bundle["models"][regime];prev=float(fit["regimes"][regime]["training_prevalence"])
        expected=sets_for(regime)
        if set(models)!=set(expected):raise ValueError("model set mismatch")
        row.update(status="evaluated_frozen_models",training_prevalence=prev,models={},subgroups={})
        for name,obj in models.items():
            if obj["features"]!=expected[name]:raise ValueError("feature mismatch "+name)
            te["p_"+name]=predict(obj["model"],obj["calibrator"],obj["features"],te)
        groups={"all_supported":te,
          "explicit_weather_code":te[te.weather_code_available.eq(True)],
          "elevation_ge500":te[te.ELEVATION.ge(500)],
          "elevation_lt500":te[te.ELEVATION.lt(500)],
          "direct_profile":te[te.era5_lwc_at_2m.notna()],
          "missing_direct_profile":te[te.era5_lwc_at_2m.isna()]}
        for g,q in groups.items():
            row["subgroups"][g]=counts(q)
        for name in models:
            y=te.fog.to_numpy();p=te["p_"+name].to_numpy()
            row["models"][name]={"metrics":metrics(y,p,prev),"calibration":calibration_diagnostics(y,p),"subgroups":{}}
            for g,q in groups.items():
                if g=="all_supported":continue
                # Explicit weather-code subset can select on outcomes, so
                # descriptive comparison only, not independent calibration.
                row["models"][name]["subgroups"][g]=metrics(q.fog,q["p_"+name],prev) if len(q) else {"n":0}
            for v in reliability(y,p):bins.append(dict(regime=regime,model=name,**v))
        pairs=[("era5","era5_thermal")]
        if regime=="day":pairs.extend([("era5_thermal","era5_thermal_reflectance"),("era5","era5_thermal_reflectance")])
        row["paired_brier_improvement"]={a+"__"+b:{g:paired_delta(te,"p_"+a,"p_"+b,g) for g in ("day","STATION","block")} for a,b in pairs}
        te["evaluation_regime"]=regime;predictions.append(te)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"frozen_test_predictions.csv.gz",index=False)
        pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
    report["warning"]="All probabilities frozen from 2024; calibration intercept/slope are diagnostics only. Known labels and matched common support, not missing times or land-area frequency. Explicit weather-code subset conditions on reporting and may enrich fog; subgroup metrics descriptive. Separate day/site/block bootstrap sensitivities, not crossed intervals. No 3D occupancy or mountain/high-resolution validation."
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("panel","train-plan","frozen","surface","satellite","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.panel,a.train_plan,a.frozen,a.surface,a.satellite,a.out)
