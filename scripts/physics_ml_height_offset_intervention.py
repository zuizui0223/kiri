"""ML-v0.17: fixed-model height-offset intervention on archived calendars.

Distinguish station-constant height mismatch from time-varying modeled
lowest-level height. No refit or new retrieval; do not read 2016 labels.
Interventions alter model features, not the physical atmosphere.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
from scripts.physics_ml_vertical_exposure_controls import read
from scripts.physics_ml_residual import prepare,supported
from scripts.weather_only_transfer import predict
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
from scripts.physics_ml_exposure_increment import metrics as site_metrics,gain as site_gain
from scripts.physics_ml_exposure_bounds_audit import sensitivity
from kiri.transfer_decomposition import auc_parts,brier_parts

KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]
H="height_offset_m"
NAMES=["surface_elev","geometry_actual","geometry_static","geometry_month","geometry_rotated"]
CONTRASTS=[("surface_elev","geometry_actual"),("surface_elev","geometry_static"),
    ("geometry_static","geometry_actual"),("geometry_static","geometry_month"),
    ("geometry_month","geometry_actual"),("geometry_rotated","geometry_actual")]

def intervention(d):
    """Compute all replacements on complete scheduled weather, without labels."""
    if d.duplicated(KEYS).any() or not np.isfinite(d[H]).all():raise ValueError("invalid keys/heights")
    if "fog" in d:raise ValueError("label in intervention frame")
    q=d.sort_values(KEYS).copy()
    q["month"]=q.slot.dt.month
    q["h_static"]=q.groupby("STATION")[H].transform("mean")
    g=q.groupby(["STATION","month"])[H]
    q["h_month"]=g.transform("mean")
    # Deterministic one-position rotation preserves each station-month height
    # distribution while breaking its exact time alignment with surface weather.
    q["h_rotated"]=g.transform(lambda v:np.roll(v.to_numpy(),1))
    if not np.allclose(q.groupby("STATION")[H].mean(),q.groupby("STATION").h_rotated.mean(),rtol=0,atol=1e-9):
        raise ValueError("rotation identity")
    return q

def height_diagnostics(d):
    q=d.copy()
    q["lowest_center_m"]=q.ELEVATION+2.-q[H]
    s=q.groupby("STATION").agg(n=(H,"size"),mean_offset=(H,"mean"),
       sd_offset=(H,"std"),range_offset=(H,lambda v:v.max()-v.min()),
       mean_lowest_center=("lowest_center_m","mean"),elevation=("ELEVATION","first")).reset_index()
    between=float(np.mean((q.h_static-q[H].mean())**2))
    within=float(np.mean((q[H]-q.h_static)**2))
    month=float(np.mean((q[H]-q.h_month)**2))
    if not np.isclose(np.var(q[H]),between+within,rtol=1e-9,atol=1e-9):
        raise ValueError("height variance identity")
    r=dict(sites=len(s),weather_rows=len(q),between_station_variance=between,
        within_station_variance=within,within_station_month_variance=month,
        between_fraction=between/(between+within) if between+within>0 else None,
        median_station_sd_m=float(s.sd_offset.median()),
        median_station_range_m=float(s.range_offset.median()),
        offset_sd_quantiles_m=s.sd_offset.dropna().quantile([.1,.5,.9]).tolist())
    return r,s

def evaluate(d,prev):
    r=dict(counts=counts(d),gate=enough(d,30),models={},contrasts={})
    if not len(d):return r
    for k in NAMES:
        m=metrics(d.fog,d[k],prev)
        a=auc_parts(d,k,"STATION")
        r["models"][k]=dict(auc=m.get("roc_auc"),bss=m.get("brier_skill"),
            within=a.get("within_auc"),station_brier=brier_parts(d,k,"STATION")[0])
    if r["gate"]:
        for a,b in CONTRASTS:r["contrasts"][a+"__"+b]={k:cluster_gain(d,a,b,k) for k in ("STATION","day","block")}
    return r

def site_table(d,saved):
    d=d.copy();d["known"]=d.fog.isin([0,1])
    v=d[d.common].copy()
    s=d.groupby("STATION").agg(n=("slot","size"),known_n=("known","sum"),weather_n=("common","sum"),
        observed_fog=("fog","sum")).reset_index()
    a=v.groupby("STATION").agg(observed_rate=("fog","mean"),matched_n=("known","sum"),
         **{k:(k,"mean") for k in NAMES}).reset_index()
    s=s.merge(a,on="STATION",how="left",validate="one_to_one")
    s["matched_n"]=s.matched_n.fillna(0)
    q=saved.merge(s,on="STATION",how="outer",validate="one_to_one",suffixes=("","_new"),indicator=True)
    if not q._merge.eq("both").all():raise ValueError("site keys")
    for k in ("n","known_n","matched_n","weather_n","observed_fog","observed_rate"):
        if not np.allclose(q[k],q[k+"_new"],rtol=0,atol=1e-12,equal_nan=True):raise ValueError("support replay "+k)
    for k,c in [("surface_elev","mean_surface_elev"),("geometry_actual","mean_geometry")]:
        if not np.allclose(q[k],q[c],rtol=0,atol=1e-8,equal_nan=True):raise ValueError("frozen prediction replay "+k)
    return q.drop(columns=["_merge"]+[k for k in q if k.endswith("_new")])

def site_report(q):
    r=dict(sites=len(q),zones=int(q.zone.nunique()),positive=int(q.observed_rate.gt(0).sum()),models={},contrasts={})
    if not len(q):return r
    for k in NAMES:r["models"][k]=site_metrics(q.observed_rate,q[k])
    if q.zone.nunique()>=5 and len(q)>=30 and q.observed_rate.gt(0).sum()>=5:
        for a,b in CONTRASTS:
            v=site_gain(q,a,b)
            if q.weather_coverage.eq(1).all() and q.known_n.eq(q.matched_n).all():
                v["missingness"]=sensitivity(q,a,b,np.ones(len(q)))
            r["contrasts"][a+"__"+b]=v
    return r

def run(old,source,sourceweather,target,targetweather,parent,out):
    old,source,sourceweather,target,targetweather,parent,out=map(pathlib.Path,
         (old,source,sourceweather,target,targetweather,parent,out))
    out.mkdir(parents=True,exist_ok=True)
    j=json.loads((old/"summary.json").read_text());p=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if j["status"]!="retrospective_vertical_value_vs_geometry_support" or p["versions"]!=versions:
        raise ValueError("archive provenance")
    b=joblib.load(old/"models.joblib")
    if b["features"]!=FEATURES:raise ValueError("feature definitions")
    m=b["models"];prev=p["regimes"]["night"]["reference_prevalence"]
    a=read(source/"source_calendar_predictions.csv.gz")
    c=read(target/"predictions.csv.gz");c=c[c.scope.eq("augmented")].copy()
    if len(a)!=45019 or len(c)!=30960:raise ValueError("calendar count")
    saved=read(old/"site_predictors.csv.gz")
    r=dict(status="retrospective_height_offset_static_dynamic_intervention",
        source_runs=[49068002288,49065979858,49047884070],groups={},
        warning="Model-specific feature replacements can be off-manifold; not physical experiments or causal attribution. Station means use the entire scheduled weather calendar, not observed labels, and are not deployable past-only forecasts. All 2018/2019 panels previously inspected. No 2016 data used, no refit, annual or fine-grid claim.")
    sites=[]
    for year,frame,weather in [(2019,a,sourceweather),(2018,c,targetweather)]:
        w=read(weather/"surface_route_pairs.csv.gz")
        if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("weather keys")
        chk=w[KEYS+GEO].merge(frame[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
        for k in GEO:
            if not np.allclose(chk[k],chk[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("geometry replay")
        d=supported(prepare(features(w.drop(columns="fog"))))
        # Match V0.15 common finite profile / score support, before using labels.
        cols=["surface_t_K","surface_depression_K","wind10_ms","era5_lowest_rh_water",
            "era5_lowest_cloud_fraction","era5_lowest_lwc","physics_proximity"]
        d=d[np.isfinite(d[cols].to_numpy(float)).all(axis=1)].copy()
        d=intervention(d)
        z=d[KEYS].copy()
        z["surface_elev"]=predict(m["surface_elev"],d)
        z["geometry_actual"]=predict(m["geometry"],d)
        for k,h in [("geometry_static","h_static"),("geometry_month","h_month"),("geometry_rotated","h_rotated")]:
            z[k]=predict(m["geometry"],d.assign(height_offset_m=d[h]))
        full=frame[KEYS+GEO+["fog"]].merge(z,on=KEYS,how="left",validate="one_to_one")
        full["common"]=full[NAMES].notna().all(axis=1)
        site=site_table(full,saved[saved.year.eq(year)].copy())
        te=full[full.common&full.fog.notna()].copy()
        te["day"]=te.slot.dt.strftime("%Y-%m-%d")
        te=te.merge(site[["STATION","block"]],on="STATION",validate="many_to_one")
        h,st=height_diagnostics(d)
        r["groups"][str(year)]={"height":h,"event":{},"site":{}}
        print(json.dumps(dict(year=year,height=h),allow_nan=False),flush=True)
        for name,q in [("all",te),("high1500",te[te.ELEVATION.ge(1500)])]:
            v=evaluate(q,prev);r["groups"][str(year)]["event"][name]=v
            print(json.dumps(dict(year=year,event_group=name,counts=v["counts"],gate=v["gate"],
                models={k:{x:y[x] for x in ("auc","bss","within")} for k,y in v["models"].items()},
                contrasts={k:v["STATION"] for k,v in v["contrasts"].items()}),allow_nan=False),flush=True)
        keep=site.weather_coverage.ge(.8)&site.matched_n.ge(30)&site[NAMES].notna().all(axis=1)
        for name,q in [("known_ge30",site[keep]),("coverage_ge80",site[keep&site.label_coverage.ge(.8)])]:
            v=site_report(q);r["groups"][str(year)]["site"][name]=v
            print(json.dumps(dict(year=year,site_group=name,**v),allow_nan=False),flush=True)
        sites.append(site.merge(st,on="STATION",how="left",validate="one_to_one"))
    pd.concat(sites,ignore_index=True).to_csv(out/"site_diagnostics.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("old","source","sourceweather","target","targetweather","parent","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
