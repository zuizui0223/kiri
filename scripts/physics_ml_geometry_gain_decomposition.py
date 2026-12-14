"""V0.18: stronger surface-only control and error decomposition across three years.

No new model fitting or weather retrieval. Previously inspected outcomes.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.physics_ml_vertical_exposure_controls import read
from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
from scripts.physics_ml_height_offset_intervention import intervention
from scripts.physics_ml_residual import prepare,supported
from scripts.weather_only_transfer import predict
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
from scripts.fresh_global_calendar import blocks,zones
from kiri.transfer_decomposition import auc_parts,brier_parts

KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]
BASE=["surface","surface_elev","geometry","geometry_static","geometry_mask","thermo_cover","full"]
NAMES=BASE+["half_"+k for k in BASE]
CONTRASTS=[("surface","surface_elev"),("surface","geometry"),("surface","geometry_static"),
           ("surface_elev","geometry"),("geometry_static","geometry"),
           ("geometry","geometry_mask"),("geometry_mask","thermo_cover"),("thermo_cover","full")]
CONTRASTS += [("half_"+a,"half_"+b) for a,b in CONTRASTS]
EXPECTED={2016:(25250,288,10891,98,164),2018:(30960,357,13908,205,224),2019:(45019,520,16570,155,264)}

def decomposition(d,a,b):
    """Exactly partition the Brier gain into site-mean and centered terms."""
    p,pa=brier_parts(d,a,"STATION");q,pb=brier_parts(d,b,"STATION")
    z=pa.merge(pb,on="STATION",validate="one_to_one",suffixes=("_a","_b"))
    if not z.n_a.eq(z.n_b).all():raise ValueError("unequal rows")
    n=z.n_a.to_numpy(float)
    v=np.column_stack([z.brier_a-z.brier_b,z.between_a-z.between_b,z.within_a-z.within_b])
    if not np.allclose(v[:,0],v[:,1]+v[:,2],atol=1e-12,rtol=0):raise ValueError("gain identity")
    row=np.average(v,axis=0,weights=n)
    equal=v.mean(axis=0)
    rng=np.random.default_rng(180)
    draws=[]
    for _ in range(2000):
        ii=rng.integers(0,len(z),len(z))
        draws.append(np.average(v[ii],axis=0,weights=n[ii]))
    ci=np.quantile(draws,[.025,.975],axis=0).T.tolist()
    names=["total","site_mean","centered"]
    r={k:dict(gain=float(row[i]),site_interval=ci[i],equal_site_gain=float(equal[i])) for i,k in enumerate(names)}
    error=(d[a]-d.fog)**2-(d[b]-d.fog)**2
    r["fog_contribution"]=float(error[d.fog.eq(1)].sum()/len(d))
    r["nonfog_contribution"]=float(error[d.fog.eq(0)].sum()/len(d))
    r["site_mean_fraction"]=float(row[1]/row[0]) if abs(row[0])>1e-12 else None
    z["total_gain"]=v[:,0];z["mean_gain"]=v[:,1];z["centered_gain"]=v[:,2]
    return r,z

def evaluate(d,prev):
    r=dict(counts=counts(d),gate=enough(d,30),models={},contrasts={})
    if not len(d):return r
    for k in NAMES:
        m=metrics(d.fog,d[k],prev)
        r["models"][k]=dict(auc=m.get("roc_auc"),bss=m.get("brier_skill"),
            rank=auc_parts(d,k,"STATION"),brier=brier_parts(d,k,"STATION")[0])
    if r["gate"]:
        for a,b in CONTRASTS:
            v,_=decomposition(d,a,b)
            v["day"]=cluster_gain(d,a,b,"day");v["block"]=cluster_gain(d,a,b,"block")
            r["contrasts"][a+"__"+b]=v
    return r

def replay(year,frame,w,models,surface,rate,saved):
    if frame.duplicated(KEYS).any() or w.duplicated(KEYS).any():raise ValueError("duplicate keys")
    if not frame.slot.dt.year.eq(year).all() or not w.slot.dt.year.eq(year).all():raise ValueError("wrong year")
    if "fog" not in w or w.fog.notna().any():raise ValueError("weather not label independent")
    n,sites,known,fog,obs_sites=EXPECTED[year]
    if (len(frame),frame.STATION.nunique(),int(frame.fog.notna().sum()),int(frame.fog.sum()))!=(n,sites,known,fog):
        raise ValueError("calendar identity")
    c=w[KEYS+GEO].merge(frame[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(c[k],c[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("query geometry")
    d=supported(prepare(features(w.drop(columns="fog"))))
    need=["surface_t_K","surface_depression_K","wind10_ms","era5_lowest_rh_water",
          "era5_lowest_cloud_fraction","era5_lowest_lwc","physics_proximity"]
    d=d[np.isfinite(d[need].to_numpy(float)).all(axis=1)].copy()
    d=intervention(d)
    q=d[KEYS+["h_static"]].copy()
    q["surface"]=predict(surface,d)
    for k in BASE:
        if k in ("surface","geometry_static"):continue
        q[k]=predict(models[k],d)
    q["geometry_static"]=predict(models["geometry"],d.assign(height_offset_m=d.h_static))
    for k in BASE:q["half_"+k]=.5*q[k]+.5*rate
    z=frame[KEYS+GEO+["fog"]].merge(q,on=KEYS,how="left",validate="one_to_one")
    z["common"]=z[NAMES].notna().all(axis=1)
    te=z[z.common&z.fog.notna()].copy()
    if (len(te),int(te.fog.sum()),te.STATION.nunique())!=(known,fog,obs_sites):raise ValueError("known support replay")
    if year==2016:
        cols=[k for k in BASE if k not in ("surface","geometry_static")]
        check=te.merge(frame[KEYS+cols+["common"]],on=KEYS,validate="one_to_one",suffixes=("","_old"))
        if not check.common_old.all():raise ValueError("2016 support mismatch")
        for k in cols:
            if not np.allclose(check[k],check[k+"_old"],rtol=0,atol=1e-8):raise ValueError("2016 score replay "+k)
    else:
        g=z[z.common].groupby("STATION")[[k for k in BASE if k not in ("surface","geometry_static")]].mean().reset_index()
        a=g.merge(saved[saved.year.eq(year)],on="STATION",validate="one_to_one")
        for k in BASE:
            if k in ("surface","geometry_static"):continue
            if not np.allclose(a[k],a["mean_"+k],rtol=0,atol=1e-8,equal_nan=True):raise ValueError("site score replay "+k)
    te["day"]=te.slot.dt.strftime("%Y-%m-%d")
    te["block"]=blocks(te.LONGITUDE,te.LATITUDE);te["zone"]=zones(te.LONGITUDE,te.LATITUDE)
    return z,te

def run(old,control,parent,source,sourceweather,target,targetweather,fresh,freshweather,out):
    old,control,parent,source,sourceweather,target,targetweather,fresh,freshweather,out=map(pathlib.Path,
        (old,control,parent,source,sourceweather,target,targetweather,fresh,freshweather,out))
    out.mkdir(parents=True,exist_ok=True)
    p=json.loads((parent/"summary.json").read_text())
    for root,status in [(old,"retrospective_vertical_value_vs_geometry_support"),
                        (control,"retrospective_matched_event_learning_exposure_increment"),
                        (fresh,"fresh_2016_frozen_vertical_and_site_validation")]:
        if json.loads((root/"summary.json").read_text())["status"]!=status:raise ValueError("archive provenance")
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    if p["versions"]!=ver:raise ValueError("runtime")
    b=joblib.load(old/"models.joblib");c=joblib.load(control/"models.joblib")
    if b["features"]!=FEATURES or not np.isclose(b["training_rate"],c["training_rate"],rtol=0,atol=1e-12):
        raise ValueError("source model mismatch")
    saved=read(old/"site_predictors.csv.gz")
    a=read(source/"source_calendar_predictions.csv.gz")
    t=read(target/"predictions.csv.gz");t=t[t.scope.eq("augmented")].copy()
    f=read(fresh/"calendar_predictions.csv.gz")
    prev=p["regimes"]["night"]["reference_prevalence"]
    r=dict(status="retrospective_geometry_gain_error_decomposition",groups={},
        warning="All years inspected. Fixed models and common support. Site-mean residual decomposition is descriptive, not causal; no annual or fine-resolution claim. Static calendar means are not past-only forecast features.")
    tables=[]
    for year,frame,weather in [(2019,a,sourceweather),(2018,t,targetweather),(2016,f,freshweather)]:
        w=read(weather/"surface_route_pairs.csv.gz")
        z,te=replay(year,frame,w,b["models"],c["models"]["surface"],b["training_rate"],saved)
        r["groups"][str(year)]={}
        for name,d in [("all",te),("high1500",te[te.ELEVATION.ge(1500)])]:
            v=evaluate(d,prev);r["groups"][str(year)][name]=v
            primary=["surface__geometry","surface__geometry_static","surface_elev__geometry",
                     "half_surface__half_geometry","half_geometry_mask__half_thermo_cover"]
            print(json.dumps(dict(year=year,group=name,counts=v["counts"],gate=v["gate"],
                models={k:dict(auc=m["auc"],bss=m["bss"],within=m["rank"]["within_auc"],
                    between=m["rank"]["between_auc"]) for k,m in v["models"].items()},
                contrasts={k:v["contrasts"][k] for k in primary if k in v["contrasts"]}),allow_nan=False),flush=True)
        for name,d in [("below_minus100",te[te.h_static.lt(-100)]),("near_pm100",te[te.h_static.between(-100,100)]),
                       ("above_plus100",te[te.h_static.gt(100)])]:
            if not len(d):continue
            v=dict(counts=counts(d),mean_offset=float(d.h_static.mean()),
                observed=float(d.fog.mean()),
                model_means={k:float(d[k].mean()) for k in ("surface","surface_elev","geometry")},
                gain_surface_geometry=float(((d.surface-d.fog)**2-(d.geometry-d.fog)**2).mean()))
            r["groups"][str(year)][name]=v
            print(json.dumps(dict(year=year,offset_group=name,**v),allow_nan=False),flush=True)
        _,s=decomposition(te,"surface","geometry")
        tables.append(s.assign(year=year))
    pd.concat(tables,ignore_index=True).to_csv(out/"site_gain_decomposition.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("old","control","parent","source","sourceweather","target","targetweather","fresh","freshweather","out"):
        p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
