"""V0.24: observed local weather substitution on fixed V0.23 night hours.

Same-time diagnostic, not a label-free prediction product. Re-fetch exact
routine reports to obtain their QC-filtered TMP/DEW/WND. No event/site fit.
"""
import argparse,concurrent.futures,io,json,pathlib,re
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts import global_visibility as gv
from scripts.terrain_thermo_reference import temp
from kiri.antecedent_thermo import wind_speed
from kiri.satellite_metrics import solar_elevation
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from scripts.physics_ml_archived_density_audit import dense_calendar,features,score,MODELS,SURFACE
from scripts.physics_ml_exposure_increment import metrics as site_metrics,gain
from scripts.weather_calibrate import metrics
from scripts.external_profile_benchmark import counts,enough
from scripts.physics_ml_matched_controls import cluster_gain
from kiri.transfer_decomposition import auc_parts

OBS=["obs_t_K","obs_td_K","obs_wind_ms"]
REPORT=["STATION","slot","time","REPORT_TYPE"]
VARIANTS=["native","local_thermo","local_wind","local_all"]
NAMES=[k+"_"+v for k in MODELS for v in VARIANTS]

def decode(raw,sid,slots):
    # Same report selection as global_visibility.process, prior to weather QC.
    need={"STATION","DATE","REPORT_TYPE","VIS","TMP","DEW","WND",*GEO}
    if not need<=set(raw):raise ValueError("missing routine weather fields")
    d=raw[raw.STATION.eq(sid)&raw.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    d["time"]=pd.to_datetime(d.DATE,utc=True,errors="coerce")
    d=d.dropna(subset=["time"])
    d["slot"]=d.time.dt.round("h")
    d["offset_minutes"]=(d.time-d.slot).abs().dt.total_seconds()/60
    d=d[d.offset_minutes.le(20)&d.slot.isin(slots)].copy()
    for k in GEO:d[k]=pd.to_numeric(d[k],errors="coerce")
    d["obs_t_K"]=d.TMP.map(temp);d["obs_td_K"]=d.DEW.map(temp)
    d["obs_wind_ms"]=d.WND.map(wind_speed)
    # Conflicting duplicates are not resolved by choosing favorable weather.
    bad=d.groupby(REPORT,dropna=False)[OBS].transform("nunique").gt(1).any(axis=1)
    d.loc[bad,OBS]=np.nan
    d=d.sort_values(["offset_minutes","time","REPORT_TYPE"]).drop_duplicates(KEYS)
    d=d[d.LATITUDE.between(-90,90)&d.LONGITUDE.between(-180,180)].copy()
    mw=[k for k in d if re.fullmatch(r"MW[1-7]",k)]
    aw=[k for k in d if re.fullmatch(r"AW[1-4]",k)]
    m=[list(filter(lambda v:v is not None,map(gv.code,row))) for row in d[mw].itertuples(index=False,name=None)] if mw else [[] for _ in range(len(d))]
    a=[list(filter(lambda v:v is not None,map(gv.code,row))) for row in d[aw].itertuples(index=False,name=None)] if aw else [[] for _ in range(len(d))]
    d["fog"]=[gv.fog(v,x,y) for v,x,y in zip(d.VIS.map(gv.visibility),m,a)]
    d.loc[d.obs_td_K.gt(d.obs_t_K+.5),["obs_t_K","obs_td_K"]]=np.nan
    d["obs_depression_K"]=d.obs_t_K-d.obs_td_K
    return d[KEYS+["time"]+GEO+["fog"]+OBS+["obs_depression_K"]]

def fetch_one(sid,archived,key):
    if key!=f"2017/{sid}.csv":raise ValueError("unexpected source key")
    with gv.session() as session:
        raw=pd.read_csv(io.BytesIO(gv.get(session,gv.BASE+"/"+key).content),dtype=str,low_memory=False)
    d=decode(raw,sid,archived.slot)
    q=archived.merge(d,on=KEYS,how="left",validate="one_to_one",suffixes=("","_raw"),indicator=True)
    if not q._merge.eq("both").all() or not q.time.eq(q.time_raw).all():
        raise ValueError("report time replay")
    for k in GEO+["fog"]:
        if not np.allclose(q[k],q[k+"_raw"],rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError("report replay "+k)
    return q[KEYS+OBS+["obs_depression_K"]]

def substitute(d,variant):
    q=d.copy()
    if variant in ("local_thermo","local_all"):
        q["surface_t_K"]=q.obs_t_K
        q["surface_depression_K"]=q.obs_depression_K
    if variant in ("local_wind","local_all"):q["wind10_ms"]=q.obs_wind_ms
    return q

def err(a,b):
    v=np.asarray(a)-np.asarray(b)
    return dict(rmse=float(np.sqrt(np.mean(v*v))),bias=float(v.mean()))

def assess(d,site,prev):
    r=dict(counts=counts(d),event_gate=enough(d,30),event={},site={},site_contrasts={},weather={})
    if not len(d):return r,pd.DataFrame()
    for a,b in [("surface_t_K","obs_t_K"),("surface_depression_K","obs_depression_K"),
                ("wind10_ms","obs_wind_ms")]:
        r["weather"][a]=err(d[a],d[b])
    for k in NAMES:
        m=metrics(d.fog,d[k],prev)
        r["event"][k]=dict(auc=m.get("roc_auc"),bss=m.get("brier_skill"),within=auc_parts(d,k,"STATION").get("within_auc"))
    if r["event_gate"]:
        r["event_contrasts"]={k+"__"+v:{g:cluster_gain(d,k+"_native",k+"_"+v,g) for g in ("STATION","day","block")}
            for k in MODELS for v in VARIANTS[1:]}
    a=d.groupby("STATION").agg(matched_n=("fog","size"),observed=("fog","mean"),**{k:(k,"mean") for k in NAMES}).reset_index()
    a=site.merge(a,on="STATION",how="left",validate="one_to_one")
    a["matched_n"]=a.matched_n.fillna(0)
    a["local_support"]=a.matched_n/a.hourly_matched_n
    a["eligible"]=a.matched_n.ge(30)&a.local_support.ge(.8)
    t=a[a.eligible].copy()
    r["site_gate"]=bool(len(t)>=30 and t.zone.nunique()>=5 and t.ref_fog.gt(0).sum()>=5)
    r["site_support"]=dict(sites=len(t),zones=int(t.zone.nunique()),positive=int(t.ref_fog.gt(0).sum()),
        median_local_support=float(a.local_support.median()))
    if len(t):
        r["site"]={k:dict(same_hour=site_metrics(t.observed,t[k]),reference=site_metrics(t.ref_rate,t[k])) for k in NAMES}
        r["site"]["observed"]=site_metrics(t.ref_rate,t.observed)
    if r["site_gate"]:
        for k in MODELS:
            for v in VARIANTS[1:]:
                aa,bb=k+"_native",k+"_"+v
                r["site_contrasts"][k+"__"+v]={
                    "same_hour":gain(t.assign(observed_rate=t.observed),aa,bb),
                    "reference":gain(t.assign(observed_rate=t.ref_rate),aa,bb)}
    return r,a

def run(density,result,temporal,weather,annual,control,old,parent,out):
    density,result,temporal,weather,annual,control,old,parent,out=map(pathlib.Path,
        (density,result,temporal,weather,annual,control,old,parent,out))
    out.mkdir(parents=True,exist_ok=True)
    if json.loads((density/"summary.json").read_text())["status"]!="retrospective_archived_surface_density_audit":
        raise ValueError("V0.23 provenance")
    s=read(density/"site_density.csv.gz")
    if len(s)!=54 or not s.common_eligible.all() or s.zone.nunique()!=18:raise ValueError("cohort identity")
    o=read(result/"site_predictions.csv.gz")
    o=o[o.STATION.isin(s.STATION)]
    off=o.set_index("STATION").static_offset_km
    if len(off)!=54 or not np.isfinite(off).all():raise ValueError("offset replay")
    tp=json.loads((temporal/"plan.json").read_text())
    if tp["year"]!=2017 or len(tp["sites"])!=412:raise ValueError("temporal metadata")
    keys={str(x["id"]):x["source_key"] for x in tp["sites"]}
    dc=dense_calendar()
    cal=pd.DataFrame(tp["schedule"]);cal.slot=pd.to_datetime(cal.slot,utc=True)
    if not pd.DatetimeIndex(cal.slot).equals(dc):raise ValueError("calendar replay")
    paths=sorted(weather.rglob("weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six weather shards")
    w=pd.concat([read(p) for p in paths],ignore_index=True)
    if w.duplicated(KEYS).any() or "fog" in w or not w.slot.isin(dc).all():raise ValueError("weather identity")
    f=s[["STATION"]+GEO+["zone","block"]].merge(pd.DataFrame({"slot":dc}),how="cross")
    f=f[solar_elevation(f.slot.dt,f.LONGITUDE,f.LATITUDE)<=-5].copy()
    f=f.merge(w[w.STATION.isin(s.STATION)],on=KEYS,how="left",validate="one_to_one")
    native=f.native_lat.notna()&f.native_lon.notna()
    if not ((f.loc[native,"LATITUDE"]-f.loc[native,"native_lat"]).abs().le(.125001)&
        ((f.loc[native,"LONGITUDE"]-f.loc[native,"native_lon"]+180)%360-180).abs().le(.125001)).all():
        raise ValueError("weather geometry")
    f=features(f,off)
    c=joblib.load(control/"models.joblib");b=joblib.load(old/"models.joblib")
    spec=json.loads((parent/"summary.json").read_text())
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["versions"]!=ver or not np.isclose(b["training_rate"],c["training_rate"]):raise ValueError("model identity")
    rate=b["training_rate"]
    native=score(f,c,b,rate)
    for k in MODELS:
        m=native.groupby("STATION")[k].mean().reindex(s.STATION)
        if not np.allclose(m,s["hourly_"+k],rtol=0,atol=1e-8):raise ValueError("V0.23 score replay "+k)
    f=f.merge(native.rename(columns={k:k+"_native" for k in MODELS}),on=KEYS,validate="one_to_one")
    paths=sorted(annual.rglob("annual_reports.csv.gz"))
    if len(paths)!=4:raise ValueError("four annual shards")
    y=pd.concat([read(p) for p in paths],ignore_index=True)
    if y.duplicated(KEYS).any() or (int(y.fog.notna().sum()),int(y.fog.sum()))!=(1184365,11085):raise ValueError("annual counts")
    # Archived observation identity and strict ML geometry/night support.
    a=y.merge(f[KEYS+GEO],on=KEYS,how="inner",validate="one_to_one",suffixes=("","_plan"))
    ok=(a.LATITUDE-a.LATITUDE_plan).abs().le(.001)&((a.LONGITUDE-a.LONGITUDE_plan+180)%360-180).abs().le(.001)&(a.ELEVATION-a.ELEVATION_plan).abs().le(10)
    ok &= solar_elevation(a.slot.dt,a.LONGITUDE,a.LATITUDE)<=-5
    a=a[ok].copy()
    f=f.merge(a[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one")
    matched=f.fog.notna()&f[[k+"_native" for k in MODELS]].notna().all(axis=1)
    count=f.assign(matched=matched).groupby("STATION").matched.sum().reindex(s.STATION)
    if not np.array_equal(count,s.hourly_matched_n):raise ValueError("V0.23 matched denominator")
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures={ex.submit(fetch_one,sid,q[KEYS+["time"]+GEO+["fog"]],keys[sid]):sid for sid,q in a.groupby("STATION")}
        for fu in concurrent.futures.as_completed(futures):
            sid=futures[fu]
            try:
                z=fu.result();rows.append(z);rec=dict(station=sid,status="ok",rows=len(z),complete=int(z[OBS].notna().all(axis=1).sum()))
            except Exception as e:rec=dict(station=sid,status="failed",error=repr(e))
            ledger.append(rec);print(json.dumps(rec),flush=True)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no verified local observations")
    z=pd.concat(rows,ignore_index=True)
    f=f.merge(z,on=KEYS,how="left",validate="one_to_one")
    common=matched.to_numpy()&f[OBS+["obs_depression_K"]].notna().all(axis=1).to_numpy()
    d=f[common].copy()
    for v in VARIANTS[1:]:
        z=score(substitute(d,v),c,b,rate)
        d=d.merge(z.rename(columns={k:k+"_"+v for k in MODELS}),on=KEYS,validate="one_to_one")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    if not d[NAMES].notna().all().all():raise ValueError("unequal substitution support")
    report=dict(status="retrospective_local_weather_substitution",planned_sites=54,
        verified_stations=sum(x["status"]=="ok" for x in ledger),original_matched=int(matched.sum()),
        common_matched=len(d),groups={},warning="Observed simultaneous TMP/DEW/WND may respond to fog or enter ERA5 assimilation; substitution is off-distribution model sensitivity, not a prospective or causal fog retrieval. Site means use identical complete report slots only; reference remains V0.23's disjoint observed rate.")
    sites=[]
    for name,q,t in [("all",d,s),("new_test_block",d[d.STATION.isin(s[s.new_test_block].STATION)],s[s.new_test_block])]:
        r,a=assess(q,t,spec["regimes"]["night"]["reference_prevalence"])
        report["groups"][name]=r;print(json.dumps(dict(group=name,**r),allow_nan=False),flush=True)
        if len(a):sites.append(a.assign(group=name))
    if sites:pd.concat(sites,ignore_index=True).to_csv(out/"site_substitution.csv.gz",index=False)
    d[KEYS+GEO+["fog"]+SURFACE+OBS+["obs_depression_K"]+NAMES].to_csv(out/"matched_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("density","result","temporal","weather","annual","control","old","parent","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
