"""V0.21: sparse-weather scores versus a disjoint dense night-report reference.

Freeze 2019 site regressions; 2017 reference excludes every sampled day.
No 2017 fitting, selection of positive sites, or new event learner.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts import physics_ml_fresh_2018 as base
from scripts.fresh_global_calendar import blocks,zones
from kiri.satellite_metrics import solar_elevation

YEAR=2017
KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]
HOURS=pd.date_range("2017-01-01",periods=8760,freq="h",tz="UTC")
SITE_MODELS=["rich","rich_offset","offset_half_surface","offset_half_cal_signed_offset",
    "offset_half_geometry_static","offset_half_full"]
EVENT=["surface","cal_signed_offset","geometry_static","full"]
PAIRS=[("rich","rich_offset"),("rich_offset","offset_half_surface"),
    ("offset_half_surface","offset_half_cal_signed_offset"),
    ("offset_half_surface","offset_half_geometry_static"),
    ("offset_half_geometry_static","offset_half_full"),
    ("offset_half_cal_signed_offset","offset_half_full")]
def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    for k in ("slot","time"):
        if k in d:d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    return d

def frame(p):
    base.YEAR=YEAR
    return base.query_frame(p)

def freeze_plan(source,temporal,ml2018,ml2016,regional,globaltrain,trainplan,out):
    import joblib,scipy,sklearn,xgboost as xgb
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from scripts.physics_ml_exposure_static_controls import MODELS
    from scripts.physics_ml_exposure_increment import eligible,ALPHA,enough
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    source=pathlib.Path(source)
    if json.loads((source/"summary.json").read_text())["status"]!="retrospective_exposure_increment_beyond_static_geometry":
        raise ValueError("source provenance")
    a=read(source/"site_predictors.csv.gz");a=a[a.year.eq(2019)].copy()
    tr=eligible(a)
    if (len(a),len(tr),tr.zone.nunique(),int(tr.observed_rate.gt(0).sum()))!=(520,213,31,51):
        raise ValueError("source eligibility")
    def fit_rows(d):
        if not enough(d):raise ValueError("insufficient source")
        result={}
        for k in SITE_MODELS:
            m=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
            m.fit(d[MODELS[k]],np.sqrt(d.observed_rate));result[k]=m
        return result
    fs={k:MODELS[k] for k in SITE_MODELS}
    models=fit_rows(tr)
    byzone={zone:fit_rows(tr[~tr.zone.eq(zone)]) for zone in sorted(tr.zone.unique())}
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    joblib.dump(dict(models=models,byzone=byzone,features=fs,versions=ver,
        source_run=49074545509,source_sites=len(tr)),out/"site_models.joblib")
    # Only metadata and existing source geography enter the target plan.
    p=json.loads((pathlib.Path(temporal)/"plan.json").read_text())
    if p["year"]!=2017 or len(p["sites"])!=412:raise ValueError("wrong target metadata")
    t=pd.DataFrame(p["sites"])
    a0=json.loads(pathlib.Path(trainplan).read_text())
    if a0["year"]!=2024:raise ValueError("wrong training plan")
    s=pd.DataFrame(a0["sites"])
    prior=pd.concat([read(regional),read(globaltrain)],ignore_index=True)
    ids=set(a.STATION)|set(s.id.astype(str))|set(prior.STATION)
    bb=set(a.block)|set(blocks(s.LON,s.LAT))|set(blocks(prior.LONGITUDE,prior.LATITUDE))
    t=t[~t.id.astype(str).isin(ids)&~t.block.isin(bb)].copy()
    if t.id.duplicated().any() or t.block.duplicated().any():raise ValueError("duplicate target sites")
    # Earlier test-panel overlaps flagged, not chosen using outcomes.
    oi=set();ob=set()
    for root,y,n in [(ml2018,2018,357),(ml2016,2016,288)]:
        q=json.loads((pathlib.Path(root)/"plan.json").read_text())
        if q["year"]!=y or len(q["sites"])!=n:raise ValueError("prior test plan")
        q=pd.DataFrame(q["sites"]);oi.update(q.id.astype(str));ob.update(blocks(q.LON,q.LAT))
    t["new_test_block"]=~t.id.astype(str).isin(oi)&~t.block.isin(ob)
    t["band"]=np.select([t["ELEV(M)"].ge(1500),t["ELEV(M)"].ge(500)],[2,1],default=0)
    base.YEAR=YEAR
    v=dict(status="fixed_2017_disjoint_night_reference_plan",year=YEAR,
        sites=t[["id","LAT","LON","ELEV(M)","block","zone","band","new_test_block"]].to_dict("records"),
        schedule=base.schedule().astype(str).tolist(),source_ids_excluded=len(ids),source_blocks_excluded=len(bb))
    f=frame(v)
    if set(f.STATION)&ids or set(f.block)&bb:raise ValueError("training overlap")
    (out/"plan.json").write_text(json.dumps(v,indent=2,allow_nan=False))
    f.assign(fog=np.nan).to_csv(out/"queries.csv.gz",index=False)
    r=dict(status=v["status"],source_sites=len(tr),planned_sites=len(t),zones=int(t.zone.nunique()),
        night_slots=len(f),new_test_block_sites=int(t.new_test_block.sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

def reference_mask(hours,lon,lat,sample_days):
    night=np.asarray(solar_elevation(hours,lon,lat)<=-5)
    return night&~hours.normalize().isin(sample_days)

def reference(planroot,annual,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text());f=frame(p)
    paths=sorted(pathlib.Path(annual).rglob("annual_reports.csv.gz"))
    if len(paths)!=4:raise ValueError("four frozen annual shards")
    y=pd.concat([read(x) for x in paths],ignore_index=True)
    if y.duplicated(KEYS).any() or not y.slot.dt.year.eq(YEAR).all() or not y.fog.dropna().isin([0,1]).all():
        raise ValueError("annual report identity")
    if (int(y.fog.notna().sum()),int(y.fog.sum()))!=(1184365,11085):
        raise ValueError("V0.65 annual count replay")
    by={k:v for k,v in y.groupby("STATION")}
    days=pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).normalize().unique()
    if len(days)!=48:raise ValueError("sample-day identity")
    rows=[];labels=[]
    for s in p["sites"]:
        sid=str(s["id"]);g=by.get(sid,y.iloc[:0]).copy()
        # Use strict original ML geometry matching for sample and reference.
        ok=(g.LATITUDE-s["LAT"]).abs().le(.001)&((g.LONGITUDE-s["LON"]+180)%360-180).abs().le(.001)&(g.ELEVATION-s["ELEV(M)"]).abs().le(10)
        if len(g):ok &= solar_elevation(g.slot.dt,g.LONGITUDE,g.LATITUDE)<=-5
        g["fog"]=g.fog.where(ok)
        ix=HOURS.get_indexer(g.slot)
        if (ix<0).any():raise ValueError("report hour lattice")
        v=np.full(len(HOURS),np.nan);v[ix]=g.fog.to_numpy(float)
        m=reference_mask(HOURS,s["LON"],s["LAT"],days)
        sm=f[f.STATION.eq(sid)].slot
        si=HOURS.get_indexer(sm)
        if (si<0).any() or m[si].any():raise ValueError("sample/reference overlap")
        n=int(m.sum());k=int(np.isfinite(v[m]).sum());pos=int(np.nansum(v[m]))
        months=0
        for month in range(1,13):
            mm=m&(HOURS.month==month)
            if mm.any() and np.isfinite(v[mm]).mean()>=.5:months+=1
        sk=int(np.isfinite(v[si]).sum());sf=int(np.nansum(v[si]))
        rows.append(dict(STATION=sid,zone=s["zone"],block=s["block"],new_test_block=s["new_test_block"],
            ref_n=n,ref_known=k,ref_fog=pos,ref_rate=pos/k if k else np.nan,
            ref_coverage=k/n if n else 0.,months_ge50=months,
            dense_eligible=bool(n and k/n>=.7 and months>=10),
            sample_n=len(si),sample_known=sk,sample_fog=sf,sample_rate=sf/sk if sk else np.nan))
        labels.append(pd.DataFrame({"STATION":sid,"slot":sm.to_numpy(),"fog":v[si]}))
    q=pd.DataFrame(rows);a=q[q.dense_eligible]
    gate=bool(len(a)>=30 and a.zone.nunique()>=5 and a.ref_fog.gt(0).sum()>=5)
    r=dict(status="2017_disjoint_reference_support",planned_sites=len(q),reference_n=int(q.ref_n.sum()),
        reference_known=int(q.ref_known.sum()),reference_fog=int(q.ref_fog.sum()),
        dense_sites=len(a),dense_zones=int(a.zone.nunique()),dense_positive=int(a.ref_fog.gt(0).sum()),
        dense_new_test_blocks=int(a.new_test_block.sum()),sample_known=int(q.sample_known.sum()),
        sample_fog=int(q.sample_fog.sum()),gate=gate)
    q.to_csv(out/"reference_sites.csv.gz",index=False)
    pd.concat(labels,ignore_index=True).to_csv(out/"sample_labels.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    # No changing site selection or coverage gates if support is inadequate.
    import os
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f0:f0.write("proceed="+str(gate).lower()+"\n")

def evaluate(parent,control,old,context,planroot,reference_root,surface,out):
    import joblib,scipy,sklearn,xgboost as xgb
    from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
    from scripts.physics_ml_height_offset_intervention import intervention
    from scripts.physics_ml_residual import prepare,supported,apply_cal,prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_static_context_calibration import calibration_features,score
    from scripts.physics_ml_exposure_increment import summarize,WEATHER,RAW,metrics,gain
    from scripts.physics_ml_exposure_bounds_audit import sensitivity,pair_order,rate_bounds
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent,control,old,context,planroot,reference_root=map(pathlib.Path,(parent,control,old,context,planroot,reference_root))
    p=json.loads((planroot/"plan.json").read_text());f=frame(p)
    b=joblib.load(old/"models.joblib");c=joblib.load(control/"models.joblib")
    cal=joblib.load(context/"calibrators.joblib");frozen=joblib.load(planroot/"site_models.joblib")
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if frozen["versions"]!=ver or cal["versions"]!=ver or b["features"]!=FEATURES:raise ValueError("frozen identity")
    orig=joblib.load(parent/"models.joblib")["night"]["augmented"]
    w=read(surface)
    if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("weather not label independent")
    chk=w[KEYS+GEO].merge(f[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(chk[k],chk[k+"_plan"],atol=1e-10,rtol=0):raise ValueError("weather geometry")
    d=supported(prepare(features(w.drop(columns="fog"))))
    need=WEATHER+RAW[:3]+["physics_proximity"]
    d=intervention(d[np.isfinite(d[need].to_numpy(float)).all(axis=1)].copy())
    q=d[KEYS+["h_static"]].copy()
    q["p_hgb"]=predict(orig["hgb"],d)
    q["p_physics_calibrated"]=apply_cal(orig["cals"]["physics_calibrated"],prior_margin(d,orig["prior"]))
    q["surface"]=predict(c["models"]["surface"],d)
    q["geometry_static"]=predict(b["models"]["geometry"],d.assign(height_offset_m=d.h_static))
    q["full"]=predict(b["models"]["full"],d)
    a=score(calibration_features(d,c["models"]["surface"]),cal["models"])
    q=q.merge(a[KEYS+["cal_signed_offset"]],on=KEYS,validate="one_to_one")
    for k in EVENT:q["half_"+k]=.5*q[k]+.5*b["training_rate"]
    z=f.merge(q,on=KEYS,how="left",validate="one_to_one")
    x=summarize(z.assign(fog=np.nan),w,YEAR)
    a=q.groupby("STATION").agg(static_offset_km=("h_static",lambda v:v.mean()/1000),
        common_n=("slot","size"),**{"mean_"+k:("half_"+k,"mean") for k in EVENT}).reset_index()
    x=x.merge(a,on="STATION",how="left",validate="one_to_one")
    if not x.common_n.fillna(0).eq(x.weather_n).all():raise ValueError("common support mismatch")
    for k in EVENT:x["log_half_"+k]=np.log1p(x["mean_"+k]/.01)
    # Freeze every target prediction before opening the observed reference table.
    for k,fs in frozen["features"].items():
        ok=np.isfinite(x[fs].to_numpy(float)).all(axis=1)
        x["pred_"+k]=np.nan;x["excluded_"+k]=np.nan
        if ok.any():
            x.loc[ok,"pred_"+k]=np.clip(frozen["models"][k].predict(x.loc[ok,fs]),0,1)**2
            for zone in sorted(x.loc[ok,"zone"].unique()):
                te=ok&x.zone.eq(zone);m=frozen["byzone"].get(zone,frozen["models"])[k]
                x.loc[te,"excluded_"+k]=np.clip(m.predict(x.loc[te,fs]),0,1)**2
    r=read(reference_root/"reference_sites.csv.gz")
    if r.STATION.duplicated().any() or set(r.STATION)!=set(x.STATION):raise ValueError("reference identity")
    x=x.merge(r.drop(columns=["zone","block"]),on="STATION",validate="one_to_one")
    x["observed_rate"]=x.ref_rate
    x["oracle_sample"]=x.sample_rate
    names=["pred_"+k for k in SITE_MODELS]+["excluded_"+k for k in SITE_MODELS]
    keep=x.dense_eligible&x.weather_coverage.ge(.8)&np.isfinite(x[names].to_numpy(float)).all(axis=1)
    report=dict(status="disjoint_night_reference_exposure_validation",planned_sites=len(x),
        groups={},warning="2017 reports previously inspected for calendar design, but target is new for fixed ML/site models. Reference is disjoint sampled days with available routine night labels, not annual physical fog. No target fitting; model selection not permitted.")
    for key,v in [("dense",x[keep]),("new_test_block",x[keep&x.new_test_block]),
        ("sample_known_ge30",x[keep&x.sample_known.ge(30)]),("sample_coverage_ge80",x[keep&x.sample_known.ge(.8*x.sample_n)])]:
        t=dict(sites=len(v),zones=int(v.zone.nunique()),positive=int(v.ref_fog.gt(0).sum()),
            gate=bool(len(v)>=30 and v.zone.nunique()>=5 and v.ref_fog.gt(0).sum()>=5),models={},contrasts={})
        if len(v):
            for k in names+["mean_"+k for k in EVENT]:
                t["models"][k]=metrics(v.ref_rate,v[k])
            o=v[v.sample_known.ge(30)&v.sample_rate.notna()]
            if len(o):t["oracle_observed_sample"]=dict(sites=len(o),**metrics(o.ref_rate,o.sample_rate))
        if t["gate"]:
            u=v.assign(observed_fog=v.ref_fog,known_n=v.ref_known,n=v.ref_n)
            lo,hi=rate_bounds(u.observed_fog,u.known_n,u.n)
            for pre in ("pred_","excluded_"):
                for a,b in PAIRS:
                    aa,bb=pre+a,pre+b;g=gain(u,aa,bb)
                    g["bounds"]=sensitivity(u,aa,bb,np.ones(len(u)))
                    g["orders"]=pair_order(u[aa],u[bb],lo,hi)
                    t["contrasts"][aa+"__"+bb]=g
        report["groups"][key]=t
        print(json.dumps(dict(group=key,sites=t["sites"],zones=t["zones"],positive=t["positive"],gate=t["gate"],
            models=t["models"],oracle=t.get("oracle_observed_sample"),contrasts={
                k:{"gain":v["gain"],"interval":v["interval"],"missing_lower":v["bounds"]["bounds"]["1.0"]["lower"],
                   "orders":v["orders"]} for k,v in t["contrasts"].items()}),allow_nan=False),flush=True)
    x.to_csv(out/"site_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,keys in [("freeze_plan",["source","temporal","ml2018","ml2016","regional","globaltrain","trainplan","out"]),
                      ("reference",["planroot","annual","out"]),
                      ("evaluate",["parent","control","old","context","planroot","reference_root","surface","out"])]:
        a=sub.add_parser(mode)
        for k in keys:a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
