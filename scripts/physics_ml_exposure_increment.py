"""ML-v0.11: does vertical-model information improve site frequency beyond climate?

Fit fixed equal-site ridge only on 2020 source for primary 2018 transfer.
Archived label-free night weather and frozen scores, no new retrieval or event fit.
Previously inspected panels; no pristine independent confirmation.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from scripts.physics_ml_residual import physics_proxy
from scripts.fresh_global_calendar import blocks,zones

KEYS=["STATION","slot"]
GEO=["LATITUDE","LONGITUDE","ELEVATION"]
WEATHER=["surface_t_K","surface_depression_K","wind10_ms"]
RAW=["era5_lowest_rh_water","era5_lowest_cloud_fraction","era5_lowest_lwc",
     "era5_lwc_at_2m","era5_nearest_liquid_level_offset_m","era5_profile_ok"]
PROBS=["p_physics_calibrated","p_hgb"]
BASIC=["sin_lat","abs_lat","sin_lon","cos_lon","log_elev","t_mean","t_sd","d_mean","d_sd","wind_mean","wind_sd"]
RICH=BASIC+["t_q05","t_q95","d_q05","d_q95","wind_q90","d_le1","d_le2","d_le5","humid_calm"]
PROFILE=["rh_mean","cloud_mean","log_lwc_mean","lwc_ge001","log_proximity_mean","direct_fraction"]
FOG=["log_hgb","log_physics","log_half"]
SETS={"basic":BASIC,"rich":RICH,"rich_profile":RICH+PROFILE,
      "rich_fog":RICH+FOG,"rich_profile_fog":RICH+PROFILE+FOG}
ALPHA=10.

def read(p,cols=None):
    d=pd.read_csv(p,usecols=cols,dtype={"STATION":str},low_memory=False)
    if "slot" in d:d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def summarize(p,w,year):
    p=p.copy();w=w.copy()
    if p.duplicated(KEYS).any() or w.duplicated(KEYS).any():raise ValueError("duplicate keys")
    if not p.slot.dt.year.eq(year).all() or not w.slot.dt.year.eq(year).all():raise ValueError("wrong years")
    if "fog" in w and w.fog.notna().any():raise ValueError("observed label in weather")
    if not p.fog.dropna().isin([0,1]).all():raise ValueError("bad labels")
    if p.groupby("STATION")[GEO].nunique().gt(1).any().any():raise ValueError("moving metadata")
    if not np.isfinite(p[GEO].to_numpy(float)).all():raise ValueError("metadata")
    w=w[KEYS+GEO+WEATHER+RAW].copy()
    for k in WEATHER+RAW[:-1]:w[k]=pd.to_numeric(w[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    w["proximity"]=physics_proxy(w)
    chk=w[KEYS+GEO].merge(p[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(chk[k],chk[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("weather geography mismatch")
    q=p[KEYS+GEO+["fog"]+PROBS].merge(w.drop(columns=GEO),on=KEYS,how="left",validate="one_to_one")
    f=WEATHER+RAW[:3]+["proximity"]+PROBS
    ok=np.isfinite(q[f].to_numpy(float)).all(axis=1)
    if not (q.loc[ok,PROBS].ge(0)&q.loc[ok,PROBS].le(1)).all().all():raise ValueError("probability range")
    q["weather_common"]=ok
    q["known"]=q.fog.isin([0,1])
    q["matched"]=q.known&ok
    s=q.groupby("STATION",sort=True).agg(n=("slot","size"),weather_n=("weather_common","sum"),
         known_n=("known","sum"),matched_n=("matched","sum"),observed_fog=("fog","sum"),
         LATITUDE=("LATITUDE","first"),LONGITUDE=("LONGITUDE","first"),ELEVATION=("ELEVATION","first")).reset_index()
    s["block"]=blocks(s.LONGITUDE,s.LATITUDE);s["zone"]=zones(s.LONGITUDE,s.LATITUDE)
    s["weather_coverage"]=s.weather_n/s.n;s["label_coverage"]=s.matched_n/s.n
    v=q[ok].copy()
    v["target_label"]=v.fog
    v["d_le1"]=v.surface_depression_K.le(1).astype(float);v["d_le2"]=v.surface_depression_K.le(2).astype(float)
    v["d_le5"]=v.surface_depression_K.le(5).astype(float)
    v["humid_calm"]=(v.surface_depression_K.le(2)&v.wind10_ms.le(2)).astype(float)
    v["lwc_ge001"]=v.era5_lowest_lwc.ge(.01).astype(float)
    v["direct"]=v.era5_lwc_at_2m.notna().astype(float)
    v["half"]=.5*v.p_hgb+.5*v.p_physics_calibrated
    a=v.groupby("STATION",sort=True).agg(
        observed_rate=("target_label","mean"),
        t_mean=("surface_t_K","mean"),t_sd=("surface_t_K","std"),t_q05=("surface_t_K",lambda x:x.quantile(.05)),t_q95=("surface_t_K",lambda x:x.quantile(.95)),
        d_mean=("surface_depression_K","mean"),d_sd=("surface_depression_K","std"),d_q05=("surface_depression_K",lambda x:x.quantile(.05)),d_q95=("surface_depression_K",lambda x:x.quantile(.95)),
        wind_mean=("wind10_ms","mean"),wind_sd=("wind10_ms","std"),wind_q90=("wind10_ms",lambda x:x.quantile(.9)),
        d_le1=("d_le1","mean"),d_le2=("d_le2","mean"),d_le5=("d_le5","mean"),humid_calm=("humid_calm","mean"),
        rh_mean=("era5_lowest_rh_water","mean"),cloud_mean=("era5_lowest_cloud_fraction","mean"),
        lwc_mean=("era5_lowest_lwc","mean"),lwc_ge001=("lwc_ge001","mean"),proximity_mean=("proximity","mean"),direct_fraction=("direct","mean"),
        hgb_mean=("p_hgb","mean"),physics_mean=("p_physics_calibrated","mean"),half_mean=("half","mean")).reset_index()
    s=s.merge(a,on="STATION",how="left",validate="one_to_one")
    s["abs_lat"]=abs(s.LATITUDE);s["sin_lat"]=np.sin(np.deg2rad(s.LATITUDE))
    s["sin_lon"]=np.sin(np.deg2rad(s.LONGITUDE));s["cos_lon"]=np.cos(np.deg2rad(s.LONGITUDE))
    s["log_elev"]=np.log1p(np.maximum(s.ELEVATION,0))
    for k,src,den in [("log_lwc_mean","lwc_mean",.01),("log_proximity_mean","proximity_mean",.01),
        ("log_hgb","hgb_mean",.01),("log_physics","physics_mean",.01),("log_half","half_mean",.01)]:
        s[k]=np.log1p(s[src]/den)
    return s

def eligible(d,high=False):
    cols=sorted(set(sum(SETS.values(),[])))+["observed_rate"]
    ok=d.weather_coverage.ge(.8)&d.matched_n.ge(30)&np.isfinite(d[cols].to_numpy(float)).all(axis=1)
    if high:ok &=d.label_coverage.ge(.8)
    return d[ok].copy()

def enough(d):return len(d)>=30 and d.observed_rate.gt(0).sum()>=5 and d.zone.nunique()>=5
def fit(a,b,fs):
    m=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
    m.fit(a[fs],np.sqrt(a.observed_rate))
    return np.clip(m.predict(b[fs]),0,1)**2

def metrics(y,p):
    e=np.asarray(p)-np.asarray(y);rho=spearmanr(y,p).statistic if np.ptp(y)>0 and np.ptp(p)>0 else np.nan
    return dict(rmse=float(np.sqrt(np.mean(e*e))),mae=float(abs(e).mean()),bias=float(e.mean()),
                rho=float(rho) if np.isfinite(rho) else None)

def gain(d,a,b):
    v=(d[a]-d.observed_rate)**2-(d[b]-d.observed_rate)**2
    x=d.assign(gain=v).groupby("zone").gain.agg(["sum","size"]).to_numpy(float)
    if len(x)<5:return dict(gain=float(v.mean()),zones=len(x),interval=None)
    rng=np.random.default_rng(611)
    z=x[rng.integers(0,len(x),size=(1000,len(x)))].sum(axis=1)
    return dict(gain=float(v.mean()),zones=len(x),interval=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist())

def evaluate(a,b,mode):
    r=dict(mode=mode,source_sites=len(a),source_positive=int(a.observed_rate.gt(0).sum()),source_zones=int(a.zone.nunique()),
        test_sites=len(b),test_positive=int(b.observed_rate.gt(0).sum()),test_zones=int(b.zone.nunique()),gate=False)
    if not enough(a) or not enough(b):return r,b
    z=b.copy()
    for k in ["constant"]+list(SETS):z["pred_"+k]=np.nan
    if mode=="transfer":
        z["pred_constant"]=a.observed_rate.mean()
        for k,fs in SETS.items():z["pred_"+k]=fit(a,z,fs)
    elif mode=="within_2018_zone_cv":
        for zone in sorted(z.zone.unique()):
            tr=a[~a.zone.eq(zone)];te=z.zone.eq(zone)
            if len(tr)<20 or tr.observed_rate.gt(0).sum()<5:return r,b
            z.loc[te,"pred_constant"]=tr.observed_rate.mean()
            for k,fs in SETS.items():z.loc[te,"pred_"+k]=fit(tr,z.loc[te],fs)
    else:raise ValueError("mode")
    cols=["pred_"+k for k in ["constant"]+list(SETS)]
    if not np.isfinite(z[cols].to_numpy(float)).all():raise ValueError("nonfinite predictions")
    r["gate"]=True;r["models"]={k:metrics(z.observed_rate,z["pred_"+k]) for k in ["constant"]+list(SETS)}
    for k in ("hgb","physics","half"):r["models"]["direct_"+k]=metrics(z.observed_rate,z[k+"_mean"])
    r["contrasts"]={a+"__"+b:gain(z,"pred_"+a,"pred_"+b) for a,b in [
        ("basic","rich"),("rich","rich_profile"),("rich","rich_fog"),("rich_profile","rich_profile_fog")]}
    return r,z

def run(anchor,fresh,sourceweather,targetweather,out):
    anchor,fresh,sourceweather,targetweather,out=map(pathlib.Path,(anchor,fresh,sourceweather,targetweather,out))
    out.mkdir(parents=True,exist_ok=True)
    s0=json.loads((anchor/"summary.json").read_text());s1=json.loads((fresh/"summary.json").read_text())
    if s0["status"]!="label_free_site_mean_temporal_anchor_diagnostic" or s1["status"]!="frozen_2018_night_transfer":
        raise ValueError("parent provenance")
    a=read(anchor/"calendar_predictions.csv.gz");a=a[a.scope.eq("augmented")].copy()
    b=read(fresh/"predictions.csv.gz");b=b[b.scope.eq("augmented")].copy()
    if (a.STATION.nunique(),len(a),int(a.fog.notna().sum()),int(a.fog.sum()))!=(241,19766,12349,117):
        raise ValueError("2020 calendar identity")
    if (b.STATION.nunique(),len(b),int(b.fog.notna().sum()),int(b.fog.sum()))!=(357,30960,13908,205):
        raise ValueError("2018 calendar identity")
    paths=sorted(sourceweather.rglob("surface_queries.csv.gz"))
    if len(paths)!=4:raise ValueError("four source weather shards")
    w0=pd.concat([read(x) for x in paths],ignore_index=True)
    w1=read(targetweather/"surface_route_pairs.csv.gz")
    x=summarize(a,w0,2020);y=summarize(b,w1,2018)
    if set(x.STATION)&set(y.STATION) or set(x.block)&set(y.block):raise ValueError("source/target site or block overlap")
    tr=eligible(x)
    report=dict(status="retrospective_vertical_information_beyond_climate",source_year=2020,test_year=2018,
        source_runs=[49045271635,49043420360,49047884070],predictors=SETS,alpha=ALPHA,
        source_planned_sites=len(x),test_planned_sites=len(y),groups={},
        warning="Source and target panels already inspected. Fixed ridge site regressions, source 2020 only for primary transfer; secondary 2018 leave-zone-out descriptive. Coarse climate summary comparator, not independent biological evidence. Full score calendar and incomplete observed rates differ; no annual, fine-grid or ecology release.")
    rows=[]
    for name,te in [("target_coverage_ge80",eligible(y,True)),("target_known_ge30",eligible(y))]:
        r,z=evaluate(tr,te,"transfer");report["groups"][name]=r
        if r["gate"]:rows.append(z.assign(group=name))
        print(json.dumps(dict(group=name,**r),allow_nan=False),flush=True)
        r,z=evaluate(te,te,"within_2018_zone_cv");key=name+"_zone_cv";report["groups"][key]=r
        if r["gate"]:rows.append(z.assign(group=key))
        print(json.dumps(dict(group=key,**r),allow_nan=False),flush=True)
    pd.concat([x.assign(year=2020),y.assign(year=2018)],ignore_index=True).to_csv(out/"site_predictors.csv.gz",index=False)
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("anchor","fresh","sourceweather","targetweather","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
