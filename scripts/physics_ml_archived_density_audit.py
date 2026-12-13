"""V0.23: archived hourly versus six-hourly weather, same dates and frozen models.

Surface and static geometry HGB only: archived V0.58 weather lacks full
vertical features. No new fitting, weather retrieval, or outcome selection.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.physics_ml_disjoint_reference_2017 import read,frame,HOURS,KEYS,GEO,reference_mask
from scripts.weather_only_transfer import predict
from scripts.physics_ml_exposure_increment import metrics,gain,WEATHER,RAW
from scripts.physics_ml_vertical_geometry_controls import features as profile_features
from scripts.physics_ml_residual import prepare,supported
from kiri.satellite_metrics import solar_elevation

MODELS=["surface","geometry_static"]
DESIGNS=["original","hourly"]+["sixhour_"+str(i) for i in range(6)]
SURFACE=["surface_t_K","surface_depression_K","wind10_ms"]
def dense_calendar():
    return pd.DatetimeIndex([pd.Timestamp(year=2017,month=m,day=d,tz="UTC")+pd.Timedelta(hours=h)
          for m in range(1,13) for d in (3,17) for h in range(48)])

def features(w,offset):
    q=w.copy()
    q["surface_t_K"]=q.t_K
    q["surface_depression_K"]=q.depression_K
    q["wind10_ms"]=q.wind_ms
    h=(q.slot.dt.hour+q.LONGITUDE/15)%24
    q["solar_hour_sin"]=np.sin(2*np.pi*h/24);q["solar_hour_cos"]=np.cos(2*np.pi*h/24)
    q["height_offset_m"]=q.STATION.map(offset)*1000
    return q

def score(q,c,b,rate):
    ok=np.isfinite(q[SURFACE+["solar_hour_sin","solar_hour_cos","height_offset_m","ELEVATION"]].to_numpy(float)).all(axis=1)
    z=q[KEYS].copy()
    for k,m in [("surface",c["models"]["surface"]),("geometry_static",b["models"]["geometry"])]:
        z[k]=np.nan
        if ok.any():z.loc[ok,k]=.5*predict(m,q.loc[ok])+ .5*rate
    return z

def site_summary(q):
    common=q[MODELS].notna().all(axis=1)
    known=q.fog.notna()
    matched=common&known
    n=len(q);k=int(matched.sum())
    r=dict(n=n,weather_n=int(common.sum()),known_n=int(known.sum()),matched_n=k,
        fog=int(q.loc[matched,"fog"].sum()),weather_coverage=float(common.mean()) if n else 0.,
        label_coverage=float(matched.mean()) if n else 0.,
        observed=float(q.loc[matched,"fog"].mean()) if k else np.nan)
    for name in MODELS:
        r[name]=float(q.loc[common,name].mean()) if common.any() else np.nan
        r["matched_"+name]=float(q.loc[matched,name].mean()) if k else np.nan
    return r

def reference(v,mask):
    n=int(mask.sum());k=int(np.isfinite(v[mask]).sum());f=int(np.nansum(v[mask]))
    months=sum(bool(m.any() and np.isfinite(v[m]).mean()>=.5)
        for m in (mask&(HOURS.month==month) for month in range(1,13)))
    return dict(ref_n=n,ref_known=k,ref_fog=f,ref_rate=f/k if k else np.nan,
        ref_coverage=k/n if n else 0.,ref_months=int(months),
        ref_ok=bool(n and k/n>=.7 and months>=10))

def assess(q):
    r=dict(sites=len(q),zones=int(q.zone.nunique()),positive=int(q.ref_fog.gt(0).sum()),models={},contrasts={})
    r["gate"]=bool(len(q)>=30 and r["zones"]>=5 and r["positive"]>=5)
    if not len(q):return r
    for name in DESIGNS:
        r["models"][name]={k:metrics(q.ref_rate,q[name+"_"+k]) for k in MODELS+["observed"]}
        r["models"][name]["median_slots"]=float(q[name+"_n"].median())
        r["models"][name]["same_hour"]={k:metrics(q[name+"_observed"],q[name+"_matched_"+k]) for k in MODELS}
    if r["gate"]:
        z=q.assign(observed_rate=q.ref_rate)
        for k in MODELS+["observed"]:
            for a,b in [("original","sixhour_0"),("sixhour_0","hourly"),("original","hourly")]+[
                ("sixhour_"+str(i),"hourly") for i in range(1,6)]:
                r["contrasts"][a+"__"+b+"__"+k]=gain(z,a+"_"+k,b+"_"+k)
    return r

def run(planroot,result,partition,temporal,weather,sparseweather,annual,control,old,parent,out):
    planroot,result,partition,temporal,weather,annual,control,old,parent,out=map(pathlib.Path,
        (planroot,result,partition,temporal,weather,annual,control,old,parent,out))
    out.mkdir(parents=True,exist_ok=True)
    for root,status in [(result,"disjoint_night_reference_exposure_validation"),(partition,"retrospective_disjoint_exposure_error_partition")]:
        if json.loads((root/"summary.json").read_text())["status"]!=status:raise ValueError("archive provenance")
    p=json.loads((planroot/"plan.json").read_text());f=frame(p)
    tp=json.loads((temporal/"plan.json").read_text());dc=dense_calendar()
    if tp["year"]!=2017 or len(tp["sites"])!=412:raise ValueError("temporal metadata")
    cal=pd.DataFrame(tp["schedule"]);cal.slot=pd.to_datetime(cal.slot,utc=True,errors="raise")
    if not pd.DatetimeIndex(cal.slot).equals(dc):raise ValueError("dense calendar identity")
    sparse_days=f.slot.dt.normalize().unique()
    dense_days=dc.normalize().unique()
    days=pd.DatetimeIndex(sparse_days).union(dense_days)
    if len(sparse_days)!=48 or len(dense_days)!=48 or len(days)!=96:raise ValueError("calendar overlap")
    s=read(result/"site_predictions.csv.gz")
    keep=read(partition/"site_error_components.csv.gz")
    if len(keep)!=54 or keep.STATION.duplicated().any():raise ValueError("fixed dense cohort")
    s=s[s.STATION.isin(keep.STATION)].copy()
    if len(s)!=54 or s.zone.nunique()!=18:raise ValueError("fixed site replay")
    prior=pd.DataFrame(tp["sites"]).rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"})
    site=s[["STATION"]+GEO+["zone","block","new_test_block"]].merge(prior[["STATION"]+GEO],on="STATION",validate="one_to_one",suffixes=("","_prior"))
    if len(site)!=54:raise ValueError("temporal site overlap")
    for k in GEO:
        if not np.allclose(site[k],site[k+"_prior"],rtol=0,atol=1e-10):raise ValueError("temporal station geometry")
    site=site[["STATION"]+GEO+["zone","block","new_test_block"]]
    c=joblib.load(control/"models.joblib");b=joblib.load(old/"models.joblib")
    rate=b["training_rate"]
    vers=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    if json.loads((parent/"summary.json").read_text())["versions"]!=vers or not np.isclose(c["training_rate"],rate):
        raise ValueError("frozen runtime")
    off=s.set_index("STATION").static_offset_km
    if not np.isfinite(off).all():raise ValueError("missing static offset")
    # V0.58 weather is outcome-blind; preserve missing values on the full lattice.
    paths=sorted(weather.rglob("weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six weather shards required")
    w=pd.concat([read(x) for x in paths],ignore_index=True)
    if "fog" in w or w.duplicated(KEYS).any() or not w.slot.isin(dc).all() or set(w.STATION)-set(prior.STATION):
        raise ValueError("dense archive identity")
    dense=site.merge(pd.DataFrame({"slot":dc}),how="cross")
    dense=dense[solar_elevation(dense.slot.dt,dense.LONGITUDE,dense.LATITUDE)<=-5].copy()
    dense=dense.merge(w[w.STATION.isin(site.STATION)],on=KEYS,how="left",validate="one_to_one")
    good=dense.native_lat.notna()&dense.native_lon.notna()
    if not ((dense.loc[good,"LATITUDE"]-dense.loc[good,"native_lat"]).abs().le(.125001)&
         ((dense.loc[good,"LONGITUDE"]-dense.loc[good,"native_lon"]+180)%360-180).abs().le(.125001)).all():
        raise ValueError("native weather geometry")
    ds=features(dense,off)
    ds=ds[KEYS].merge(score(ds,c,b,rate),on=KEYS,validate="one_to_one")
    # Original sparse calendar same static geometry, exact mean replay.
    sw=read(sparseweather)
    if sw.duplicated(KEYS).any() or sw.fog.notna().any():raise ValueError("sparse archive")
    fw=f[f.STATION.isin(site.STATION)][KEYS+GEO]
    # Keep the exact original profile/common-support mask on the sparse arm.
    sw=supported(prepare(profile_features(sw.drop(columns="fog"))))
    sw=sw[np.isfinite(sw[WEATHER+RAW[:3]+["physics_proximity"]].to_numpy(float)).all(axis=1)]
    sw=fw.merge(sw[KEYS+SURFACE+["solar_hour_sin","solar_hour_cos"]],on=KEYS,how="left",validate="one_to_one")
    sw["height_offset_m"]=sw.STATION.map(off)*1000
    ss=fw[KEYS].merge(score(sw,c,b,rate),on=KEYS,validate="one_to_one")
    for k in MODELS:
        m=ss.groupby("STATION")[k].mean().reindex(s.STATION)
        if not np.allclose(m,s["mean_"+k],rtol=0,atol=1e-8):raise ValueError("V0.21 sparse score replay "+k)
    # All forecasts fixed before opening archived annual observations.
    paths=sorted(annual.rglob("annual_reports.csv.gz"))
    if len(paths)!=4:raise ValueError("four report shards")
    y=pd.concat([read(x) for x in paths],ignore_index=True)
    if y.duplicated(KEYS).any() or (int(y.fog.notna().sum()),int(y.fog.sum()))!=(1184365,11085):raise ValueError("annual counts")
    by={k:v for k,v in y[y.STATION.isin(site.STATION)].groupby("STATION")}
    rows=[]
    for meta in site.to_dict("records"):
        sid=meta["STATION"];g=by[sid].copy()
        ok=(g.LATITUDE-meta["LATITUDE"]).abs().le(.001)&((g.LONGITUDE-meta["LONGITUDE"]+180)%360-180).abs().le(.001)&(g.ELEVATION-meta["ELEVATION"]).abs().le(10)
        ok &= solar_elevation(g.slot.dt,g.LONGITUDE,g.LATITUDE)<=-5
        v=np.full(len(HOURS),np.nan);idx=HOURS.get_indexer(g.slot)
        if (idx<0).any():raise ValueError("annual hour identity")
        v[idx]=g.fog.where(ok).to_numpy(float)
        mask=reference_mask(HOURS,meta["LONGITUDE"],meta["LATITUDE"],days)
        r=dict(**meta,**reference(v,mask))
        original=ss[ss.STATION.eq(sid)].copy();hourly=ds[ds.STATION.eq(sid)].copy()
        for u in (original,hourly):
            i=HOURS.get_indexer(u.slot)
            if (i<0).any() or mask[i].any():raise ValueError("reference overlap")
            u["fog"]=v[i]
        oldrow=s[s.STATION.eq(sid)].iloc[0]
        if int(original.fog.notna().sum())!=oldrow.sample_known or int(original.fog.sum())!=oldrow.sample_fog:
            raise ValueError("original observation replay")
        for name,q in [("original",original),("hourly",hourly)]+[
             ("sixhour_"+str(i),hourly[hourly.slot.dt.hour.mod(6).eq(i)]) for i in range(6)]:
            r.update({name+"_"+k:x for k,x in site_summary(q).items()})
        rows.append(r)
    a=pd.DataFrame(rows)
    ok=a.ref_ok.copy()
    for name in DESIGNS:
        ok &= a[name+"_weather_coverage"].ge(.8)&a[name+"_matched_n"].ge(30)
    report=dict(status="retrospective_archived_surface_density_audit",planned_sites=54,
        reference_days=269,dense_calendar_hours=len(dc),groups={},
        warning="All weather and report panels previously inspected. Fixed 54-site cohort; common support across all six phases. Hourly vs six-hourly contrasts hold sampled dates fixed, original calendar differs in dates. Only surface and static geometry models; no evidence about dense dynamic vertical profiles or true annual physical fog. No fitting or new retrieval.")
    for name,q in [("common",a[ok]),("new_test_block",a[ok&a.new_test_block])]:
        r=assess(q);report["groups"][name]=r
        print(json.dumps(dict(group=name,**r),allow_nan=False),flush=True)
    a["common_eligible"]=ok
    a.to_csv(out/"site_density.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("planroot","result","partition","temporal","weather","sparseweather","annual","control","old","parent","out"):
        p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
