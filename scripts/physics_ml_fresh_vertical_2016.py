"""V0.16 fresh 2016 frozen vertical-value and spatial-transfer test.
No 2016 fitting, retuning, or selection after outcomes.
"""
import argparse,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts import physics_ml_fresh_2018 as base
from scripts.satellite_station_panel import inventory
from scripts.fresh_global_calendar import blocks,zones,outside
from scripts.external_profile_benchmark import counts,enough
YEAR=2016
KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]

def frame(p):
    # Reuse exact V0.5 schedule and solar rules with explicit year.
    base.YEAR=YEAR
    return base.query_frame(p)

def choose(h,ids,bb):
    q=h.copy()
    q["block"]=blocks(q.LON,q.LAT);q["zone"]=zones(q.LON,q.LAT)
    q=q[outside(q.LON,q.LAT)&~q.id.isin(ids)&~q.block.isin(bb)].copy()
    q["band"]=np.select([q["ELEV(M)"].ge(1500),q["ELEV(M)"].ge(500)],[2,1],default=0)
    q["rank"]=q.id.map(lambda v:hashlib.sha256(("kiri-v016-2016:"+v).encode()).hexdigest())
    return q.sort_values(["band","rank"],ascending=[False,True]).drop_duplicates("block").groupby(["zone","band"]).head(8).copy()

def freeze(old,out):
    import joblib,scipy,sklearn,xgboost as xgb
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from scripts.physics_ml_exposure_increment import RICH,eligible,ALPHA
    from scripts.physics_ml_vertical_geometry_controls import FEATURES
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);old=pathlib.Path(old)
    j=json.loads((old/"summary.json").read_text())
    if j["status"]!="retrospective_vertical_value_vs_geometry_support":raise ValueError("wrong frozen source")
    b=joblib.load(old/"models.joblib")
    if b["features"]!=FEATURES or set(b["models"])!=set(FEATURES):raise ValueError("feature mismatch")
    x=pd.read_csv(old/"site_predictors.csv.gz",dtype={"STATION":str})
    x=x[x.year.eq(2019)].copy()
    a=eligible(x)
    if len(x)!=520 or len(a)!=213 or a.zone.nunique()!=31 or a.observed_rate.gt(0).sum()!=51:raise ValueError("source site replay")
    names=["rich"]+list(FEATURES)+["half_"+k for k in FEATURES]
    fs={k:RICH if k=="rich" else RICH+["log_"+k] for k in names}
    models={}
    for k,f in fs.items():
        m=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
        m.fit(a[f],np.sqrt(a.observed_rate));models[k]=m
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    b.update(site_models=models,site_features=fs,versions=versions,
        source_ids=x.STATION.tolist(),source_blocks=x.block.tolist(),source_run=49068002288)
    joblib.dump(b,out/"frozen.joblib")
    (out/"summary.json").write_text(json.dumps(dict(status="frozen_v015_event_and_2019_site_models",
        source_run=49068002288,source_sites=len(a),zones=int(a.zone.nunique()),site_features=fs,versions=versions),indent=2))
    print(json.dumps(dict(status="frozen_v015_event_and_2019_site_models",source_sites=len(a),zones=int(a.zone.nunique()))))

def plan(prior,frozen,out):
    prior=pathlib.Path(prior);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    if json.loads((pathlib.Path(frozen)/"summary.json").read_text())["status"]!="frozen_v015_event_and_2019_site_models":raise ValueError("models not frozen")
    p=json.loads((prior/"ml2018"/"plan.json").read_text())
    if p["year"]!=2018 or len(p["sites"])!=357:raise ValueError("wrong exclusion archive")
    ids=set(p["excluded_ids"]);bb=set(p["excluded_blocks"])
    ledger=[]
    for name,year,n in [("ml2018",2018,357),("onset2017",2017,412),("mountain2018",2018,243),("main2019",2019,520)]:
        root=prior/name;v=json.loads((root/"plan.json").read_text())
        if v["year"]!=year:raise ValueError("wrong prior year "+name)
        s=pd.DataFrame(v["sites"])
        if len(s)!=n or not {"id","LON","LAT"}<=set(s):raise ValueError("wrong prior geometry "+name)
        ids.update(s.id.astype(str));bb.update(blocks(s.LON,s.LAT));ledger.append(name)
    with gv.session() as s:
        inv=inventory(s,YEAR);h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    prev=h[h.id.isin(ids)&h.LAT.between(-90,90)&h.LON.between(-180,180)]
    bb.update(blocks(prev.LON,prev.LAT))
    h=h[h.id.isin(inv)&h.LAT.between(-90,90)&h.LON.between(-180,180)&
        h["ELEV(M)"].between(-100,5000)&(h.BEGIN<=20161231)&(h.END>=20160101)].drop_duplicates("id")
    q=choose(h,ids,bb);q["source_key"]=q.id.map(inv)
    base.YEAR=YEAR
    p=dict(status="fresh_2016_frozen_vertical_validation_plan",year=YEAR,schedule=base.schedule().astype(str).tolist(),
        excluded_ids=sorted(ids),excluded_blocks=sorted(bb),prior_plans=ledger,
        sites=q[["id","LAT","LON","ELEV(M)","block","zone","band","source_key"]].to_dict("records"))
    f=frame(p);(out/"plan.json").write_text(json.dumps(p,indent=2,allow_nan=False))
    f.assign(fog=np.nan).to_csv(out/"queries.csv.gz",index=False)
    r=dict(status=p["status"],sites=len(q),zones=int(q.zone.nunique()),night_slots=len(f),
        high1500=int(q.band.eq(2).sum()),excluded_ids=len(ids),excluded_blocks=len(bb))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    if len(q)<100 or q.zone.nunique()<12:raise ValueError("new geometry insufficient; no substitutions")

def acquire(planroot,out,shard):
    base.YEAR=YEAR
    base.acquire(planroot,out,shard)

def evaluate(parent,frozen,planroot,shards,surface,out):
    import scipy,sklearn,xgboost as xgb,joblib
    from scripts.physics_ml_vertical_geometry_controls import features,score,event_report,FEATURES
    from scripts.physics_ml_residual import prepare,supported,physics_proxy,apply_cal,prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_exposure_increment import summarize,eligible,enough as site_gate,metrics,gain,WEATHER,RAW
    from scripts.physics_ml_exposure_bounds_audit import sensitivity
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);b=joblib.load(pathlib.Path(frozen)/"frozen.joblib")
    spec=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if b["versions"]!=versions or spec["versions"]!=versions or b["features"]!=FEATURES:raise ValueError("runtime or frozen feature mismatch")
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    f=frame(p)
    if set(f.STATION)&(set(p["excluded_ids"])|set(b["source_ids"])) or set(f.block)&(set(p["excluded_blocks"])|set(b["source_blocks"])):raise ValueError("overlap")
    w=pd.read_csv(surface,dtype={"STATION":str},low_memory=False);w.slot=pd.to_datetime(w.slot,utc=True,errors="raise")
    if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("non-label-free weather")
    c=w[KEYS+GEO].merge(f[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(c[k],c[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("weather geometry")
    d=supported(prepare(features(w.drop(columns="fog"))))
    q=score(d,b["models"])
    # Original HGB/physics define the same weather support for climate summaries.
    orig=joblib.load(parent/"models.joblib")["night"]["augmented"]
    q["p_hgb"]=predict(orig["hgb"],d)
    q["p_physics_calibrated"]=apply_cal(orig["cals"]["physics_calibrated"],prior_margin(d,orig["prior"]))
    for k in FEATURES:q["half_"+k]=.5*q[k]+.5*b["training_rate"]
    names=list(FEATURES)+["half_"+k for k in FEATURES]
    z=f.merge(q,on=KEYS,how="left",validate="one_to_one")
    # Site and event forecasts frozen before opening observed reports.
    raw=w[KEYS+WEATHER+RAW].copy();raw["proximity"]=physics_proxy(raw)
    zz=z.merge(raw,on=KEYS,how="left",validate="one_to_one")
    ok=np.isfinite(zz[WEATHER+RAW[:3]+["proximity","p_hgb","p_physics_calibrated"]].to_numpy(float)).all(axis=1)
    zz["common"]=ok
    # Aggregate site predictors without outcomes; summarize accepts unknown fog.
    x=summarize(z.assign(fog=np.nan),w,YEAR)
    a=zz[ok].groupby("STATION")[names].mean().reset_index()
    x=x.merge(a,on="STATION",how="left",validate="one_to_one")
    for k in names:x["log_"+k]=np.log1p(x[k]/.01)
    for k,model in b["site_models"].items():
        fs=b["site_features"][k];good=np.isfinite(x[fs].to_numpy(float)).all(axis=1)
        x["pred_"+k]=np.nan
        if good.any():x.loc[good,"pred_"+k]=np.clip(model.predict(x.loc[good,fs]),0,1)**2
    paths=sorted(pathlib.Path(shards).rglob("scheduled.csv.gz"))
    if len(paths)!=4:raise ValueError("four observation shards")
    y=pd.concat([pd.read_csv(t,dtype={"STATION":str},low_memory=False) for t in paths],ignore_index=True)
    y.slot=pd.to_datetime(y.slot,utc=True,errors="raise")
    base.YEAR=YEAR
    if y.duplicated(KEYS).any() or not y.slot.isin(base.schedule()).all() or not y.fog.dropna().isin([0,1]).all() or set(y.STATION)-set(f.STATION):raise ValueError("invalid report keys")
    y["fog"]=y.fog.where(y.report_geometry_match.eq(True)&y.report_night.eq(True))
    full=zz.merge(y[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one")
    known=full[full.fog.notna()];te=known[known.common].copy()
    s=summarize(z.merge(y[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one"),w,YEAR)
    cols=["STATION","known_n","matched_n","observed_fog","observed_rate","label_coverage"]
    x=x.drop(columns=cols[1:]).merge(s[cols],on="STATION",validate="one_to_one")
    if int(s.matched_n.sum())!=len(te):raise ValueError("common support replay")
    report=dict(status="fresh_2016_frozen_vertical_and_site_validation",planned=len(f),sites=int(f.STATION.nunique()),
        known=counts(known),matched=counts(te),event={},site={},
        warning="Fresh year and disjoint blocks relative to listed prior main/temporal/mountain panels, not every Kiri study. Same-time reanalysis, not forecasting; sampled night report frequencies, not annual fog or local raster truth.")
    prev=spec["regimes"]["night"]["reference_prevalence"]
    for name,g in [("all",te),("high1500",te[te.ELEVATION.ge(1500)])]:
        r=event_report(g,prev);report["event"][name]=r
        print(json.dumps(dict(event_group=name,counts=r["counts"],gate=r["gate"],
            models={k:{m:v[m] for m in ("auc","bss","within")} for k,v in r["models"].items()},
            contrasts={k:v["STATION"] for k,v in r["contrasts"].items()}),allow_nan=False),flush=True)
    for name,g in [("coverage_ge80",eligible(x,True)),("known_ge30",eligible(x))]:
        r=dict(sites=len(g),zones=int(g.zone.nunique()),positive=int(g.observed_rate.gt(0).sum()),gate=site_gate(g),models={},contrasts={})
        if r["gate"]:
            for k in b["site_models"]:r["models"][k]=metrics(g.observed_rate,g["pred_"+k])
            for a,c in [("rich","half_geometry_mask"),("surface_elev","geometry"),
                ("half_geometry_mask","half_thermo_cover"),("half_thermo_cover","half_full")]:
                aa,bb="pred_"+a,"pred_"+c;v=gain(g,aa,bb)
                if g.weather_coverage.eq(1).all() and g.known_n.eq(g.matched_n).all():v["missingness"]=sensitivity(g,aa,bb,np.ones(len(g)))
                r["contrasts"][a+"__"+c]=v
        report["site"][name]=r;print(json.dumps(dict(site_group=name,**r),allow_nan=False),flush=True)
    x.to_csv(out/"site_predictions.csv.gz",index=False)
    full[KEYS+GEO+["fog","common"]+names].to_csv(out/"calendar_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,ks in [("freeze",["old","out"]),("plan",["prior","frozen","out"]),("acquire",["planroot","out"]),
                    ("evaluate",["parent","frozen","planroot","shards","surface","out"])]:
        a=sub.add_parser(mode)
        for k in ks:a.add_argument("--"+k,required=True)
        if mode=="acquire":a.add_argument("--shard",type=int,required=True)
    a=p.parse_args();kw=vars(a);m=kw.pop("mode");globals()[m](**kw)
