"""V0.19: source-only static-context calibration of the frozen surface HGB.

All target years already inspected. No target fitting, new weather or
physical fog-contact claim. Compare equal calibration families, not causal
effects of correlated terrain variables.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scripts.weather_only_transfer import load,raw
from scripts.physics_ml_residual import prepare,supported
from scripts.geographic_augmentation import combine
from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
from scripts.physics_ml_geometry_gain_decomposition import replay,decomposition,EXPECTED
from scripts.physics_ml_vertical_exposure_controls import read
from scripts.external_profile_benchmark import counts,enough
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import auc_parts,brier_parts
from scripts.fresh_global_calendar import blocks,zones

KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]
SETS={"margin":["margin"],"elevation":["margin","elev_km"],
      "signed_offset":["margin","offset_km"],
      "absolute_offset":["margin","abs_offset_km"],
      "native_height":["margin","lowest_km"],
      "elevation_offset":["margin","elev_km","offset_km"],
      "interaction":["margin","elev_km","offset_km","margin_elev","margin_offset"]}
NAMES=["cal_"+k for k in SETS]
CONTROLS=["surface","geometry","geometry_static"]
ALL=CONTROLS+NAMES
PAIRS=[("cal_margin","cal_signed_offset"),("cal_margin","cal_elevation"),
       ("cal_margin","cal_native_height"),("cal_absolute_offset","cal_signed_offset"),
       ("cal_elevation","cal_elevation_offset"),("cal_elevation_offset","cal_interaction"),
       ("surface","cal_elevation_offset"),("cal_elevation_offset","geometry_static"),
       ("cal_interaction","geometry_static")]
PAIRS += [("half_"+a,"half_"+b) for a,b in PAIRS]

def calibration_features(d,surface):
    q=d[KEYS].copy()
    q["margin"]=raw(surface["model"],d,surface["features"]).reshape(-1)
    q["elev_km"]=d.ELEVATION.to_numpy(float)/1000
    q["offset_km"]=d.height_offset_m.to_numpy(float)/1000
    q["abs_offset_km"]=abs(q.offset_km)
    q["lowest_km"]=q.elev_km+.002-q.offset_km
    q["margin_elev"]=q.margin*q.elev_km
    q["margin_offset"]=q.margin*q.offset_km
    if not np.isfinite(q[sorted(set(sum(SETS.values(),[])))].to_numpy(float)).all():
        raise ValueError("invalid calibration feature")
    return q

def fit_calibrators(q,y):
    if not pd.Series(y).isin([0,1]).all() or len(set(y))!=2:raise ValueError("invalid calibration labels")
    return {k:make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000)).fit(q[fs],y)
            for k,fs in SETS.items()}

def score(q,models):
    z=q[KEYS].copy()
    for k,m in models.items():z["cal_"+k]=m.predict_proba(q[SETS[k]])[:,1]
    return z

def assess(d,prev):
    r=dict(counts=counts(d),gate=enough(d,30),models={},contrasts={})
    if not len(d):return r
    for k in ALL+["half_"+k for k in ALL]:
        a=metrics(d.fog,d[k],prev)
        r["models"][k]=dict(auc=a.get("roc_auc"),bss=a.get("brier_skill"),
            within=auc_parts(d,k,"STATION").get("within_auc"),brier=brier_parts(d,k,"STATION")[0])
    if r["gate"]:
        for a,b in PAIRS:
            v,_=decomposition(d,a,b)
            v["day"]=cluster_gain(d,a,b,"day");v["block"]=cluster_gain(d,a,b,"block")
            r["contrasts"][a+"__"+b]=v
    return r

def run(parent,control,old,regional,globaltrain,trainplan,source,sourceweather,target,targetweather,fresh,freshweather,out):
    parent,control,old,source,sourceweather,target,targetweather,fresh,freshweather,out=map(pathlib.Path,
        (parent,control,old,source,sourceweather,target,targetweather,fresh,freshweather,out))
    out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((parent/"summary.json").read_text())
    for root,status in [(control,"retrospective_matched_event_learning_exposure_increment"),
        (old,"retrospective_vertical_value_vs_geometry_support"),(fresh,"fresh_2016_frozen_vertical_and_site_validation")]:
        if json.loads((root/"summary.json").read_text())["status"]!=status:raise ValueError("archive provenance")
    vers=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["versions"]!=vers:raise ValueError("runtime mismatch")
    c=joblib.load(control/"models.joblib");b=joblib.load(old/"models.joblib")
    if b["features"]!=FEATURES or not np.isclose(b["training_rate"],c["training_rate"],rtol=0,atol=1e-12):
        raise ValueError("model mismatch")
    surface=c["models"]["surface"]
    a,g=load(regional,2024),load(globaltrain,2024)
    p=json.loads(pathlib.Path(trainplan).read_text());ids={str(x["id"]) for x in p["sites"]}
    if p["year"]!=2024 or not set(a.STATION)<=ids:raise ValueError("train plan")
    _,_,combined,_=combine(a,g[~g.STATION.isin(ids)])
    d=supported(prepare(combined[combined.nominal_illumination.eq("night")]))
    tr=d[d.split.eq("train")];ca=d[d.split.eq("cal")]
    s=spec["regimes"]["night"]["scopes"]["augmented"]
    if counts(tr)!=s["train"] or counts(ca)!=s["cal"]:raise ValueError("source role replay")
    if not enough(ca,15):raise ValueError("source calibration support")
    # The base learner was fit on tr only. All new calibration fits use
    # ca exclusively, before external outcomes are opened.
    models=fit_calibrators(calibration_features(ca,surface),ca.fog)
    joblib.dump(dict(models=models,features=SETS,versions=vers,source_run=49067451347),out/"calibrators.joblib")
    saved=read(old/"site_predictors.csv.gz")
    a=read(source/"source_calendar_predictions.csv.gz")
    t=read(target/"predictions.csv.gz");t=t[t.scope.eq("augmented")].copy()
    f=read(fresh/"calendar_predictions.csv.gz")
    rate=b["training_rate"];prev=spec["regimes"]["night"]["reference_prevalence"]
    r=dict(status="retrospective_static_context_calibration",features=SETS,calibration=counts(ca),
        groups={},warning="Previously inspected 2016/2018/2019 outcomes. Calibrators fit exclusively on original 2024 calibration rows. Signed offset and native height are correlated engineering context, not measured cloud base. Standardization and penalty affect the fitted functions. No causal, annual, local-map or ecological claim.")
    tables=[]
    for year,frame,weather in [(2019,a,sourceweather),(2018,t,targetweather),(2016,f,freshweather)]:
        if set(frame.STATION)&(ids|set(combined.STATION)):raise ValueError("event station overlap")
        w=read(weather/"surface_route_pairs.csv.gz")
        z,te=replay(year,frame,w,b["models"],surface,rate,saved)
        # Exact common-score weather rows; use original same-time offset,
        # whose near-static nature was demonstrated separately in V0.17.
        q=te[KEYS].merge(w.drop(columns="fog"),on=KEYS,validate="one_to_one")
        v=score(calibration_features(q,surface),models)
        te=te.merge(v,on=KEYS,validate="one_to_one")
        for k in NAMES:te["half_"+k]=.5*te[k]+.5*rate
        r["groups"][str(year)]={}
        for name,u in [("all",te),("high1500",te[te.ELEVATION.ge(1500)])]:
            v=assess(u,prev);r["groups"][str(year)][name]=v
            selected=["cal_margin__cal_signed_offset","cal_margin__cal_elevation",
                "cal_margin__cal_native_height","cal_elevation__cal_elevation_offset",
                "cal_elevation_offset__cal_interaction","cal_elevation_offset__geometry_static",
                "half_cal_margin__half_cal_signed_offset","half_cal_elevation_offset__half_geometry_static"]
            print(json.dumps(dict(year=year,group=name,counts=v["counts"],gate=v["gate"],
                models={k:{x:m[x] for x in ("auc","bss","within")} for k,m in v["models"].items()},
                contrasts={k:v["contrasts"][k] for k in selected if k in v["contrasts"]}),allow_nan=False),flush=True)
        tables.append(te[KEYS+GEO+["fog"]+ALL+["half_"+k for k in ALL]].assign(year=year))
    pd.concat(tables,ignore_index=True).to_csv(out/"known_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","control","old","regional","globaltrain","trainplan","source","sourceweather","target","targetweather","fresh","freshweather","out"):
        p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
