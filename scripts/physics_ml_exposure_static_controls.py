"""V0.20: incremental site exposure information beyond static geometry.

Reuse archived common night calendars and fixed 2024 event models. Fit only
2019 site regressions; compare 2018 and 2016 without target refitting.
All target outcomes have been inspected previously.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.physics_ml_vertical_exposure_controls import read
from scripts.physics_ml_vertical_geometry_controls import FEATURES
from scripts.physics_ml_geometry_gain_decomposition import replay
from scripts.physics_ml_static_context_calibration import calibration_features,score,SETS as CAL_SETS
from scripts.physics_ml_exposure_increment import RICH,eligible,enough,fit,metrics,gain
from scripts.physics_ml_exposure_bounds_audit import sensitivity,pair_order,rate_bounds

KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]
SCORES=["surface","geometry_static","geometry_mask","thermo_cover","full","cal_signed_offset"]
SCORES += ["half_"+k for k in SCORES]
STATIC=RICH+["static_offset_km"]
MODELS={"rich":RICH,"rich_linear_elevation":RICH+["elevation_km"],
    "rich_offset":STATIC,"rich_abs_offset":RICH+["abs_static_offset_km"],
    "rich_native_height":RICH+["static_native_height_km"]}
for k in SCORES:MODELS["offset_"+k]=STATIC+["log_"+k]
PAIRS=[("rich","rich_offset"),("rich_linear_elevation","rich_offset"),
       ("rich_offset","offset_half_surface"),
       ("rich_offset","offset_half_geometry_static"),
       ("offset_half_surface","offset_half_cal_signed_offset"),
       ("offset_half_surface","offset_half_geometry_static"),
       ("offset_half_cal_signed_offset","offset_half_geometry_static"),
       ("offset_half_geometry_static","offset_half_geometry_mask"),
       ("offset_half_geometry_mask","offset_half_thermo_cover"),
       ("offset_half_thermo_cover","offset_half_full"),
       ("offset_half_geometry_static","offset_half_full")]
EXPECTED={2019:(520,213,162),2018:(357,183,141),2016:(288,137,112)}

def build_sites(year,frame,w,saved,b,c,cal,old_scores):
    rate=b["training_rate"]
    # The 2016 archive uses unprefixed score names. Restrict
    # replay to the original 2018/2019 schema to avoid merge suffixes.
    prior=saved[["STATION","year"]+["mean_"+k for k in ("surface_elev","geometry","geometry_mask","thermo_cover","full")]]
    z,te=replay(year,frame,w,b["models"],c["models"]["surface"],rate,prior)
    # Reuse exact scheduled common support, independent of reporting.
    d=z[z.common].copy()
    q=d[KEYS].merge(w.drop(columns="fog"),on=KEYS,validate="one_to_one")
    a=score(calibration_features(q,c["models"]["surface"]),cal)
    d=d.merge(a[KEYS+["cal_signed_offset"]],on=KEYS,validate="one_to_one")
    d["half_cal_signed_offset"]=.5*d.cal_signed_offset+.5*rate
    known=d[d.fog.notna()][KEYS+["cal_signed_offset"]]
    chk=known.merge(old_scores[old_scores.year.eq(year)][KEYS+["cal_signed_offset"]],
                    on=KEYS,validate="one_to_one",suffixes=("","_old"))
    if len(chk)!=len(te) or not np.allclose(chk.cal_signed_offset,chk.cal_signed_offset_old,rtol=0,atol=1e-8):
        raise ValueError("V0.19 score replay")
    if not np.isfinite(d[SCORES+["h_static"]].to_numpy(float)).all():raise ValueError("invalid common support")
    a=d.groupby("STATION",sort=True).agg(static_offset_km=("h_static",lambda x:x.mean()/1000),
        n_replay=("slot","size"),**{"v020_"+k:(k,"mean") for k in SCORES}).reset_index()
    x=saved[saved.year.eq(year)].copy()
    if x.STATION.duplicated().any():raise ValueError("site key")
    x=x.merge(a,on="STATION",how="left",validate="one_to_one")
    if not x.n_replay.fillna(0).eq(x.weather_n).all():raise ValueError("common weather denominator")
    x["elevation_km"]=x.ELEVATION/1000
    x["abs_static_offset_km"]=abs(x.static_offset_km)
    x["static_native_height_km"]=x.elevation_km+.002-x.static_offset_km
    for k in SCORES:x["log_"+k]=np.log1p(x["v020_"+k]/.01)
    for k in ("geometry_mask","thermo_cover","full"):
        if year!=2016:
            if not np.allclose(x["v020_"+k],x["mean_"+k],rtol=0,atol=1e-8,equal_nan=True):
                raise ValueError("V0.15 site mean replay "+k)
    base=eligible(x);high=eligible(x,True)
    if (len(x),len(base),len(high))!=EXPECTED[year]:raise ValueError("site gate replay")
    needed=sorted(set(sum(MODELS.values(),[])))
    if not np.isfinite(base[needed].to_numpy(float)).all():raise ValueError("new features missing on old eligible sites")
    return x

def compare(a,b,exclude=False):
    r=dict(source_sites=len(a),source_zones=int(a.zone.nunique()),test_sites=len(b),
        test_zones=int(b.zone.nunique()),positive_sites=int(b.observed_rate.gt(0).sum()),gate=False,
        exclude_target_zone=exclude)
    if not enough(a) or not enough(b):return r,b
    z=b.copy()
    for k in MODELS:z["pred_"+k]=np.nan
    for zone in sorted(z.zone.unique()) if exclude else [None]:
        tr=a if zone is None else a[~a.zone.eq(zone)]
        te=pd.Series(True,index=z.index) if zone is None else z.zone.eq(zone)
        if not enough(tr):return r,b
        for k,fs in MODELS.items():z.loc[te,"pred_"+k]=fit(tr,z.loc[te],fs)
    if not np.isfinite(z[["pred_"+k for k in MODELS]].to_numpy(float)).all():raise ValueError("incomplete prediction")
    r["gate"]=True;r["models"]={k:metrics(z.observed_rate,z["pred_"+k]) for k in MODELS}
    r["contrasts"]={}
    for a,b in PAIRS:
        x,y="pred_"+a,"pred_"+b
        v=gain(z,x,y)
        loss=(z[x]-z.observed_rate)**2-(z[y]-z.observed_rate)**2
        g=z.assign(delta=loss).groupby("zone").delta.agg(["sum","mean"])
        v["equal_zone_gain"]=float(g["mean"].mean());v["positive_zones"]=int(g["sum"].gt(0).sum())
        pos=g["sum"].clip(lower=0);v["largest_share_positive_gain"]=float(pos.max()/pos.sum()) if pos.sum()>0 else None
        if z.weather_coverage.eq(1).all() and z.known_n.eq(z.matched_n).all():
            lo,hi=rate_bounds(z.observed_fog,z.known_n,z.n)
            v["missingness"]=sensitivity(z,x,y,np.ones(len(z)))
            v["orders"]=pair_order(z[x],z[y],lo,hi)
        r["contrasts"][a+"__"+b]=v
    return r,z

def run(parent,control,old,context,source,sourceweather,target,targetweather,fresh,freshweather,out):
    parent,control,old,context,source,sourceweather,target,targetweather,fresh,freshweather,out=map(pathlib.Path,
        (parent,control,old,context,source,sourceweather,target,targetweather,fresh,freshweather,out))
    out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((parent/"summary.json").read_text())
    vers=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["versions"]!=vers:raise ValueError("frozen runtime")
    for root,status in [(old,"retrospective_vertical_value_vs_geometry_support"),
        (control,"retrospective_matched_event_learning_exposure_increment"),
        (context,"retrospective_static_context_calibration"),
        (fresh,"fresh_2016_frozen_vertical_and_site_validation")]:
        if json.loads((root/"summary.json").read_text())["status"]!=status:raise ValueError("archive provenance")
    b=joblib.load(old/"models.joblib");c=joblib.load(control/"models.joblib")
    cal=joblib.load(context/"calibrators.joblib")
    if b["features"]!=FEATURES or cal["versions"]!=vers or cal["features"]!=CAL_SETS:
        raise ValueError("frozen features")
    if not np.isclose(b["training_rate"],c["training_rate"],rtol=0,atol=1e-12):raise ValueError("train rate")
    saved=read(old/"site_predictors.csv.gz")
    a=read(fresh/"site_predictions.csv.gz")
    a["year"]=2016
    saved=pd.concat([saved,a],ignore_index=True)
    scores=read(context/"known_predictions.csv.gz")
    f2019=read(source/"source_calendar_predictions.csv.gz")
    f2018=read(target/"predictions.csv.gz");f2018=f2018[f2018.scope.eq("augmented")].copy()
    f2016=read(fresh/"calendar_predictions.csv.gz")
    tables={}
    for year,f,w in [(2019,f2019,sourceweather),(2018,f2018,targetweather),(2016,f2016,freshweather)]:
        tables[year]=build_sites(year,f,read(w/"surface_route_pairs.csv.gz"),saved,b,c,cal["models"],scores)
    src=tables[2019];tr=eligible(src)
    if (len(tr),tr.zone.nunique(),int(tr.observed_rate.gt(0).sum()))!=(213,31,51):raise ValueError("source gate replay")
    r=dict(status="retrospective_exposure_increment_beyond_static_geometry",models=MODELS,groups={},
        warning="No new event fit or weather; site fits use only 2019 labels. Target years previously inspected; comparison diagnostic. Weather-derived static height mismatch is not cloud-base height. No annual or ecological exposure release.")
    rows=[]
    for year in (2018,2016):
        q=tables[year]
        if set(src.STATION)&set(q.STATION) or set(src.block)&set(q.block):raise ValueError("source target leakage")
        for label,z in [("coverage_ge80",eligible(q,True)),("known_ge30",eligible(q))]:
            for exclude in (False,True):
                k=str(year)+":"+label+("_exclude_target_zone" if exclude else "")
                v,t=compare(tr,z,exclude)
                r["groups"][k]=v
                compact={name:{x:w.get(x) for x in ("gain","interval","equal_zone_gain","positive_zones","largest_share_positive_gain")}
                         | {"missing_lower":w.get("missingness",{}).get("bounds",{}).get("1.0",{}).get("lower")}
                         for name,w in v.get("contrasts",{}).items()}
                print(json.dumps(dict(group=k,sites=v["test_sites"],zones=v["test_zones"],gate=v["gate"],
                    models=v.get("models",{}),contrasts=compact),allow_nan=False),flush=True)
                if v["gate"]:rows.append(t.assign(group=k))
    pd.concat([x.assign(year=y) for y,x in tables.items()],ignore_index=True).to_csv(out/"site_predictors.csv.gz",index=False)
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"transfer_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","control","old","context","source","sourceweather","target","targetweather","fresh","freshweather","out"):
        p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
