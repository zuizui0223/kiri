"""ML-v0.15: isolate vertical thermodynamics, cloud cover and support geometry.

Frozen 2024 train/cal roles; same HGB architecture and rows. All evaluation
panels already inspected. Geometry/missingness controls explicitly separate
physical values from the availability of those values.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.weather_only_transfer import load,fit as event_fit,predict as event_predict,SETS
from scripts.physics_ml_residual import prepare,supported
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough as event_gate
from scripts.weather_calibrate import metrics as event_metrics
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.physics_ml_exposure_increment import KEYS,GEO,WEATHER,RAW,PROBS,RICH,eligible,enough,fit,metrics,gain
from scripts.physics_ml_exposure_bounds_audit import sensitivity
from scripts.physics_ml_vertical_exposure_controls import read
from kiri.profile_features import THERMO,COVER,LIQUID
from kiri.transfer_decomposition import auc_parts,brier_parts

S=list(SETS["surface"])
# Height offset and low-level height offset are deterministic transforms
# of the same support geometry; retain only one in the diagnostic geometry.
GEOM=S+["ELEVATION","height_offset_m"]
MASK_FIELDS=["era5_max_rh_near","era5_rh_at_2m","era5_cloud_fraction_near","era5_cloud_fraction_at_2m"]
MASK=["available_"+k for k in MASK_FIELDS]
BASE=GEOM+MASK
TV=["stability_proxy_K","era5_lowest_temperature_K","era5_lowest_rh_water","era5_max_rh_near","era5_rh_at_2m"]
CV=list(COVER)
FEATURES={"surface_elev":S+["ELEVATION"],"geometry":GEOM,"geometry_mask":BASE,
    "thermo":BASE+TV,"cover":BASE+CV,"thermo_cover":BASE+TV+CV,
    "full":BASE+TV+CV+LIQUID}
PAIRS=[("surface_elev","geometry"),("geometry","geometry_mask"),("geometry_mask","thermo"),
    ("geometry_mask","cover"),("geometry_mask","thermo_cover"),("thermo","thermo_cover"),
    ("cover","thermo_cover"),("thermo_cover","full")]

def features(d):
    q=d.copy()
    for k in sorted(set(sum(FEATURES.values(),[]))-set(MASK)):
        q[k]=pd.to_numeric(q[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    for k in MASK_FIELDS:q["available_"+k]=q[k].notna().astype(float)
    return q

def score(d,models):
    q=d[KEYS].copy()
    for k,m in models.items():q[k]=event_predict(m,d)
    if not np.isfinite(q[list(models)].to_numpy(float)).all():raise ValueError("nonfinite scores")
    return q

def aggregate(p,w,saved,models,rate,year):
    if p.duplicated(KEYS).any() or w.duplicated(KEYS).any() or saved.STATION.duplicated().any():
        raise ValueError("duplicate key")
    if not p.slot.dt.year.eq(year).all() or not w.slot.dt.year.eq(year).all():
        raise ValueError("wrong year")
    if "fog" in w and w.fog.notna().any():raise ValueError("weather has labels")
    c=w[KEYS+GEO].merge(p[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(c[k],c[k+"_plan"],atol=1e-10,rtol=0):raise ValueError("geometry mismatch")
    d=supported(prepare(features(w.drop(columns="fog",errors="ignore"))))
    a=score(d,models)
    z=p[KEYS+GEO+["fog"]+PROBS].merge(a,on=KEYS,how="left",validate="one_to_one")
    # Match the V0.11 complete score/physical feature support exactly.
    f=d[KEYS+WEATHER+RAW[:3]+["physics_proximity"]+MASK].copy()
    z=z.merge(f,on=KEYS,how="left",validate="one_to_one")
    ok=np.isfinite(z[WEATHER+RAW[:3]+["physics_proximity"]+PROBS].to_numpy(float)).all(axis=1)
    if not z.loc[ok,list(models)].notna().all().all():raise ValueError("unequal support")
    z["common"]=ok;z["known"]=z.fog.isin([0,1]);z["matched"]=ok&z.known
    v=z[ok].copy()
    a=z.groupby("STATION").agg(n=("slot","size"),weather_n=("common","sum"),known_n=("known","sum"),
        matched_n=("matched","sum"),observed_fog=("fog","sum")).reset_index()
    b=v.groupby("STATION").agg(observed_rate=("fog","mean"),**{"mean_"+k:(k,"mean") for k in models}).reset_index()
    a=a.merge(b,on="STATION",how="left",validate="one_to_one")
    t=saved.merge(a,on="STATION",how="outer",validate="one_to_one",suffixes=("","_new"),indicator=True)
    if not t._merge.eq("both").all():raise ValueError("site replay")
    for k in ("n","weather_n","known_n","matched_n","observed_fog","observed_rate"):
        if not np.allclose(t[k],t[k+"_new"],rtol=0,atol=1e-12,equal_nan=True):raise ValueError("calendar replay "+k)
    t=t.drop(columns=["_merge"]+[k for k in t if k.endswith("_new")])
    for k in models:
        t["log_"+k]=np.log1p(t["mean_"+k]/.01)
        t["log_half_"+k]=np.log1p((.5*t["mean_"+k]+.5*rate)/.01)
    q=v[v.fog.notna()].copy()
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    q=q.merge(t[["STATION","block"]],on="STATION",validate="many_to_one")
    for k in models:q["half_"+k]=.5*q[k]+.5*rate
    return t,q

def event_report(q,prev):
    r=dict(counts=counts(q),gate=event_gate(q,30),models={},contrasts={})
    if not len(q):return r
    for k in list(FEATURES)+["half_"+x for x in FEATURES]:
        a=event_metrics(q.fog,q[k],prev)
        r["models"][k]=dict(auc=a.get("roc_auc"),bss=a.get("brier_skill"),
            within=auc_parts(q,k,"STATION").get("within_auc"),brier=brier_parts(q,k,"STATION")[0])
    if r["gate"]:
        for a,b in PAIRS:
            for prefix in ("","half_"):
                x,y=prefix+a,prefix+b
                r["contrasts"][x+"__"+y]={k:cluster_gain(q,x,y,k) for k in ("STATION","day","block")}
    return r

def site_report(a,b,exclude=False):
    r=dict(source_sites=len(a),test_sites=len(b),source_zones=int(a.zone.nunique()),
        test_zones=int(b.zone.nunique()),gate=False,exclude_target_zone=exclude)
    if not enough(a) or not enough(b):return r,b
    z=b.copy()
    names=list(FEATURES)+["half_"+k for k in FEATURES]
    names=["rich"]+names
    def fs(k):return RICH if k=="rich" else RICH+["log_"+k]
    for k in names:z["pred_"+k]=np.nan
    for zone in sorted(z.zone.unique()) if exclude else [None]:
        tr=a if zone is None else a[~a.zone.eq(zone)]
        te=pd.Series(True,index=z.index) if zone is None else z.zone.eq(zone)
        if not enough(tr):return r,b
        for k in names:z.loc[te,"pred_"+k]=fit(tr,z.loc[te],fs(k))
    r["gate"]=True;r["models"]={k:metrics(z.observed_rate,z["pred_"+k]) for k in names}
    r["contrasts"]={}
    for a,b in PAIRS:
        for prefix in ("","half_"):
            x,y="pred_"+prefix+a,"pred_"+prefix+b
            v=gain(z,x,y)
            loss=(z[x]-z.observed_rate)**2-(z[y]-z.observed_rate)**2
            g=z.assign(delta=loss).groupby("zone").delta.agg(["sum","mean"])
            v["equal_zone_gain"]=float(g["mean"].mean());v["positive_zones"]=int(g["sum"].gt(0).sum())
            if z.weather_coverage.eq(1).all() and z.known_n.eq(z.matched_n).all():
                v["missingness"]=sensitivity(z,x,y,np.ones(len(z)))
            r["contrasts"][prefix+a+"__"+prefix+b]=v
    return r,z

def run(parent,regional,globaltrain,trainplan,source,sourceweather,target,targetweather,targetsites,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent,source,sourceweather,target,targetweather,targetsites=map(pathlib.Path,
        (parent,source,sourceweather,target,targetweather,targetsites))
    spec=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or spec["versions"]!=versions:raise ValueError("runtime")
    for root,status in [(source,"retrospective_global_spatial_transfer_2019_to_2018"),(target,"frozen_2018_night_transfer"),
        (targetsites,"retrospective_vertical_information_beyond_climate")]:
        if json.loads((root/"summary.json").read_text())["status"]!=status:raise ValueError("archive provenance")
    a,g=load(regional,2024),load(globaltrain,2024)
    plan=json.loads(pathlib.Path(trainplan).read_text());ids={str(x["id"]) for x in plan["sites"]}
    if plan["year"]!=2024 or not set(a.STATION)<=ids:raise ValueError("train plan")
    _,_,comb,_=combine(a,g[~g.STATION.isin(ids)])
    d=features(supported(prepare(comb[comb.nominal_illumination.eq("night")])))
    tr=d[d.split.eq("train")];ca=d[d.split.eq("cal")]
    original=spec["regimes"]["night"]["scopes"]["augmented"]
    if counts(tr)!=original["train"] or counts(ca)!=original["cal"]:raise ValueError("role replay")
    if not event_gate(tr,30) or not event_gate(ca,15):raise ValueError("train support")
    models={k:event_fit(tr,ca,fs) for k,fs in FEATURES.items()}
    rate=float(tr.fog.mean())
    joblib.dump(dict(models=models,training_rate=rate,features=FEATURES),out/"models.joblib")
    # All models fixed before reading target labels.
    a=read(source/"source_calendar_predictions.csv.gz")
    b=read(target/"predictions.csv.gz");b=b[b.scope.eq("augmented")].copy()
    if len(a)!=45019 or len(b)!=30960 or a.STATION.nunique()!=520 or b.STATION.nunique()!=357:raise ValueError("calendar")
    if set(a.STATION)&set(b.STATION) or (set(a.STATION)|set(b.STATION))&(ids|set(comb.STATION)):raise ValueError("overlap")
    u=read(source/"source_site_predictors.csv.gz")
    v=read(targetsites/"site_predictors.csv.gz");v=v[v.year.eq(2018)].copy()
    x,e0=aggregate(a,read(sourceweather/"surface_route_pairs.csv.gz"),u,models,rate,2019)
    y,e1=aggregate(b,read(targetweather/"surface_route_pairs.csv.gz"),v,models,rate,2018)
    if set(x.block)&set(y.block):raise ValueError("block overlap")
    tx=eligible(x);ty=eligible(y);high=eligible(y,True)
    if (len(tx),len(ty),len(high))!=(213,183,141):raise ValueError("eligibility replay")
    r=dict(status="retrospective_vertical_value_vs_geometry_support",features=FEATURES,train=counts(tr),cal=counts(ca),
        event={},site={},warning="All panels previously inspected. Missingness indicators and height geometry can proxy physical/environmental structure. Feature ablations compare predictive utility, not causal attribution. No target fitting or fine-grid/annual release.")
    prev=spec["regimes"]["night"]["reference_prevalence"]
    for year,q in [(2019,e0),(2018,e1)]:
        r["event"][str(year)]={}
        for name,z in [("all",q),("high1500",q[q.ELEVATION.ge(1500)])]:
            rec=event_report(z,prev);r["event"][str(year)][name]=rec
            print(json.dumps(dict(event_year=year,group=name,counts=rec["counts"],gate=rec["gate"],
                models={k:{m:v[m] for m in ("auc","bss","within")} for k,v in rec["models"].items()},
                contrasts={k:v["STATION"] for k,v in rec["contrasts"].items()}),allow_nan=False),flush=True)
    tables=[]
    for name,q in [("coverage_ge80",high),("known_ge30",ty)]:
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
    run(**vars(p.parse_args()))
