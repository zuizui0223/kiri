"""ML-v0.14: equal-learning controls for vertical information in site exposure.

Hold 2024 training rows, HGB architecture, calibration, calendar, source
site regression and target rows fixed. No new retrieval or target fitting.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.weather_only_transfer import load,fit as event_fit,predict as event_predict,SETS
from scripts.physics_ml_residual import prepare,supported,physics_proxy,prior_margin,apply_cal
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough as event_gate
from scripts.weather_calibrate import metrics as event_metrics
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.physics_ml_exposure_increment import (
    KEYS,GEO,WEATHER,RAW,PROBS,RICH,PROFILE,eligible,enough,fit,metrics,gain)
from scripts.physics_ml_exposure_bounds_audit import sensitivity,pair_order,rate_bounds
from kiri.transfer_decomposition import auc_parts,brier_parts

EVENT_FEATURES={"surface":SETS["surface"],"surface_elev":SETS["surface"]+["ELEVATION"],
    "thermo_cover":SETS["thermo_cover"],"full":SETS["full_weather"]}
NAMES=["surface","surface_elev","thermo_cover","full","physics","half_surface",
       "half_surface_elev","half_thermo_cover","half_full","hybrid"]
SITE_MODELS={"rich":RICH,"rich_profile":RICH+PROFILE}
for _k in NAMES:
    SITE_MODELS["rich_"+_k]=RICH+["log_"+_k]
CONTRASTS=[("rich","rich_surface"),("rich_surface","rich_surface_elev"),
    ("rich_surface_elev","rich_thermo_cover"),("rich_thermo_cover","rich_full"),
    ("rich_surface_elev","rich_full"),("rich_half_surface_elev","rich_hybrid"),
    ("rich_half_full","rich_hybrid"),("rich","rich_hybrid")]
DIRECT=[("surface","surface_elev"),("surface_elev","thermo_cover"),
    ("thermo_cover","full"),("surface_elev","full"),
    ("half_surface_elev","hybrid"),("half_full","hybrid")]

def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    if "slot" in d:d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def make_scores(d,models,bundle,rate):
    z=d[KEYS].copy()
    for k,m in models.items():z[k]=event_predict(m,d)
    z["physics"]=apply_cal(bundle["cals"]["physics_calibrated"],prior_margin(d,bundle["prior"]))
    for k in EVENT_FEATURES:z["half_"+k]=.5*z[k]+.5*rate
    z["hybrid"]=.5*z.full+.5*z.physics
    if not np.isfinite(z[NAMES].to_numpy(float)).all() or not z[NAMES].apply(lambda x:x.between(0,1)).all().all():
        raise ValueError("invalid score")
    return z

def aggregate(p,w,saved,models,bundle,rate,year):
    if p.duplicated(KEYS).any() or w.duplicated(KEYS).any() or saved.STATION.duplicated().any():
        raise ValueError("duplicate key")
    if not p.slot.dt.year.eq(year).all() or not w.slot.dt.year.eq(year).all():
        raise ValueError("wrong year")
    if "fog" in w and w.fog.notna().any():raise ValueError("weather has outcomes")
    for k in set(sum(SETS.values(),[])):
        w[k]=pd.to_numeric(w[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    chk=w[KEYS+GEO].merge(p[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(chk[k],chk[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("weather geometry mismatch")
    d=supported(prepare(w.drop(columns="fog",errors="ignore")))
    q=make_scores(d,models,bundle,rate)
    # Score all supported weather before joining archived outcome labels.
    # Verify original V0.11 complete-case mask, then keep exactly that mask.
    z=p[KEYS+GEO+["fog"]+PROBS].merge(q,on=KEYS,how="left",validate="one_to_one")
    for k,c in [("full","p_hgb"),("physics","p_physics_calibrated")]:
        if not z[k].isna().equals(z[c].isna()) or not np.allclose(z[k],z[c],rtol=0,atol=1e-8,equal_nan=True):
            raise ValueError("frozen score replay "+k)
    f=w[KEYS+WEATHER+RAW].copy()
    f["proximity"]=physics_proxy(f)
    z=z.merge(f,on=KEYS,how="left",validate="one_to_one")
    need=WEATHER+RAW[:3]+["proximity"]+PROBS
    ok=np.isfinite(z[need].to_numpy(float)).all(axis=1)
    if not z.loc[ok,NAMES].notna().all().all():raise ValueError("unequal score support")
    z["common"]=ok;z["known"]=z.fog.isin([0,1]);z["matched"]=ok&z.known
    a=z.groupby("STATION",sort=True).agg(n=("slot","size"),weather_n=("common","sum"),
        known_n=("known","sum"),matched_n=("matched","sum"),observed_fog=("fog","sum")).reset_index()
    v=z[ok].copy()
    a=a.merge(v.groupby("STATION",sort=True).agg(observed_rate=("fog","mean"),
        **{"mean_"+k:(k,"mean") for k in NAMES}).reset_index(),on="STATION",how="left",validate="one_to_one")
    t=saved.merge(a,on="STATION",how="outer",validate="one_to_one",suffixes=("","_new"),indicator=True)
    if not t._merge.eq("both").all():raise ValueError("site calendar mismatch")
    for k in ("n","weather_n","known_n","matched_n","observed_fog","observed_rate"):
        if not np.allclose(t[k],t[k+"_new"],rtol=0,atol=1e-12,equal_nan=True):
            raise ValueError("V0.11 site replay "+k)
    for k,c in [("mean_full","hgb_mean"),("mean_physics","physics_mean"),("mean_hybrid","half_mean")]:
        if not np.allclose(t[k],t[c],rtol=0,atol=1e-8,equal_nan=True):raise ValueError("archived mean replay "+k)
    t=t.drop(columns=["_merge"]+[k for k in t if k.endswith("_new")])
    for k in NAMES:t["log_"+k]=np.log1p(t["mean_"+k]/.01)
    z=v[v.fog.notna()].copy()
    z["day"]=z.slot.dt.strftime("%Y-%m-%d")
    z=z.merge(t[["STATION","block"]],on="STATION",validate="many_to_one")
    return t,z

def event_report(d,prev):
    r=dict(counts=counts(d),gate=event_gate(d,30),models={},contrasts={})
    if not len(d):return r
    for k in NAMES:
        r["models"][k]=dict(metrics=event_metrics(d.fog,d[k],prev),
            within=auc_parts(d,k,"STATION"),station_brier=brier_parts(d,k,"STATION")[0])
    if r["gate"]:
        for a,b in DIRECT:r["contrasts"][a+"__"+b]={k:cluster_gain(d,a,b,k) for k in ("STATION","day","block")}
    return r

def site_report(a,b,exclude=False):
    r=dict(source_sites=len(a),source_zones=int(a.zone.nunique()),test_sites=len(b),
        test_zones=int(b.zone.nunique()),test_positive=int(b.observed_rate.gt(0).sum()),gate=False,exclude_target_zone=exclude)
    if not enough(a) or not enough(b):return r,b
    z=b.copy()
    for k in SITE_MODELS:z["pred_"+k]=np.nan
    if not exclude:
        for k,fs in SITE_MODELS.items():z["pred_"+k]=fit(a,z,fs)
    else:
        for zone in sorted(z.zone.unique()):
            tr=a[~a.zone.eq(zone)];te=z.zone.eq(zone)
            if not enough(tr):return r,b
            for k,fs in SITE_MODELS.items():z.loc[te,"pred_"+k]=fit(tr,z.loc[te],fs)
    cols=["pred_"+k for k in SITE_MODELS]
    if not np.isfinite(z[cols].to_numpy(float)).all():raise ValueError("incomplete site predictions")
    r["gate"]=True;r["models"]={k:metrics(z.observed_rate,z["pred_"+k]) for k in SITE_MODELS}
    for k in NAMES:r["models"]["direct_"+k]=metrics(z.observed_rate,z["mean_"+k])
    r["contrasts"]={}
    for k,l in CONTRASTS:
        x,y="pred_"+k,"pred_"+l
        v=gain(z,x,y)
        # Complete-score target sites allow exact V0.13 missing-report bounds.
        if z.weather_coverage.eq(1).all() and z.known_n.eq(z.matched_n).all():
            v["missingness"]=sensitivity(z,x,y,np.ones(len(z)))
            lo,hi=rate_bounds(z.observed_fog,z.known_n,z.n)
            v["orders"]=pair_order(z[x],z[y],lo,hi)
        loss=(z[x]-z.observed_rate)**2-(z[y]-z.observed_rate)**2
        g=z.assign(delta=loss).groupby("zone").delta.agg(["sum","size","mean"])
        v["equal_zone_gain"]=float(g["mean"].mean())
        v["positive_zones"]=int(g["sum"].gt(0).sum())
        pos=g["sum"].clip(lower=0)
        v["largest_share_positive_gain"]=float(pos.max()/pos.sum()) if pos.sum()>0 else None
        r["contrasts"][k+"__"+l]=v
    return r,z

def run(parent,regional,globaltrain,trainplan,source,sourceweather,target,targetweather,targetsites,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent,source,sourceweather,target,targetweather,targetsites=map(pathlib.Path,
        (parent,source,sourceweather,target,targetweather,targetsites))
    p=json.loads((parent/"summary.json").read_text())
    s=json.loads((source/"summary.json").read_text())
    t=json.loads((target/"summary.json").read_text())
    j=json.loads((targetsites/"summary.json").read_text())
    vers=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
              sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if p["status"]!="exploratory_physics_ml_offset_benchmark" or p["versions"]!=vers:raise ValueError("frozen runtime")
    if s["status"]!="retrospective_global_spatial_transfer_2019_to_2018" or t["status"]!="frozen_2018_night_transfer" or j["status"]!="retrospective_vertical_information_beyond_climate":
        raise ValueError("archive provenance")
    a,g=load(regional,2024),load(globaltrain,2024)
    plan=json.loads(pathlib.Path(trainplan).read_text())
    ids={str(v["id"]) for v in plan["sites"]}
    if plan["year"]!=2024 or not set(a.STATION)<=ids:raise ValueError("train plan")
    _,_,combined,_=combine(a,g[~g.STATION.isin(ids)])
    d=supported(prepare(combined[combined.nominal_illumination.eq("night")]))
    tr=d[d.split.eq("train")];ca=d[d.split.eq("cal")]
    spec=p["regimes"]["night"]["scopes"]["augmented"]
    if counts(tr)!=spec["train"] or counts(ca)!=spec["cal"]:raise ValueError("train role replay")
    if not event_gate(tr,30) or not event_gate(ca,15):raise ValueError("fit support")
    bundle=joblib.load(parent/"models.joblib")["night"]["augmented"]
    if bundle["hgb"]["features"]!=EVENT_FEATURES["full"]:raise ValueError("full feature identity")
    models={k:event_fit(tr,ca,fs) for k,fs in EVENT_FEATURES.items() if k!="full"}
    models["full"]=bundle["hgb"]
    rate=float(tr.fog.mean())
    joblib.dump(dict(models=models,training_rate=rate,source_run=49044492743),out/"models.joblib")
    # All new event fits frozen before opening 2019/2018 labels.
    a=read(source/"source_calendar_predictions.csv.gz")
    b=read(target/"predictions.csv.gz");b=b[b.scope.eq("augmented")].copy()
    if len(a)!=45019 or a.STATION.nunique()!=520 or len(b)!=30960 or b.STATION.nunique()!=357:
        raise ValueError("calendar identity")
    if set(a.STATION)&set(b.STATION) or (set(a.STATION)|set(b.STATION))&(ids|set(combined.STATION)):
        raise ValueError("station overlap")
    u=read(source/"source_site_predictors.csv.gz")
    v=read(targetsites/"site_predictors.csv.gz");v=v[v.year.eq(2018)].copy()
    x,e0=aggregate(a,read(sourceweather/"surface_route_pairs.csv.gz"),u,models,bundle,rate,2019)
    y,e1=aggregate(b,read(targetweather/"surface_route_pairs.csv.gz"),v,models,bundle,rate,2018)
    if set(x.block)&set(y.block):raise ValueError("source target block overlap")
    tx=eligible(x);ty=eligible(y)
    if (len(tx),len(ty),len(eligible(y,True)))!=(213,183,141):raise ValueError("source/test eligibility replay")
    r=dict(status="retrospective_matched_event_learning_exposure_increment",source_runs=[49044492743,49065979858,49047884070,49064881154],
        train=counts(tr),cal=counts(ca),training_rate=rate,features=EVENT_FEATURES,
        site_models=SITE_MODELS,event={},site={},warning="Matched HGB controls and fixed source-only ridge. All historical panels previously inspected. Target labels never used in fits. Site means use shared supported scheduled slots, not annual exposure. Profile input may proxy other processes; no causal claim or map release.")
    prev=p["regimes"]["night"]["reference_prevalence"]
    for year,z in [(2019,e0),(2018,e1)]:
        r["event"][str(year)]={}
        for name,q in [("all",z),("high1500",z[z.ELEVATION.ge(1500)])]:
            rec=event_report(q,prev);r["event"][str(year)][name]=rec
            print(json.dumps(dict(event_year=year,group=name,counts=rec["counts"],gate=rec["gate"],
                 models={k:dict(auc=v["metrics"].get("roc_auc"),bss=v["metrics"].get("brier_skill"),
                     within=v["within"].get("within_auc")) for k,v in rec["models"].items()},
                 contrasts={k:v["STATION"] for k,v in rec["contrasts"].items()}),allow_nan=False),flush=True)
    tables=[]
    for name,q in [("coverage_ge80",eligible(y,True)),("known_ge30",ty)]:
        for excluded in (False,True):
            key=name+("_exclude_target_zone" if excluded else "")
            rec,z=site_report(tx,q,excluded);r["site"][key]=rec
            print(json.dumps(dict(site_group=key,**rec),allow_nan=False),flush=True)
            if rec["gate"]:tables.append(z.assign(group=key))
    pd.concat([x.assign(year=2019),y.assign(year=2018)],ignore_index=True).to_csv(out/"site_predictors.csv.gz",index=False)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"site_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","regional","globaltrain","trainplan","source","sourceweather","target","targetweather","targetsites","out"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
