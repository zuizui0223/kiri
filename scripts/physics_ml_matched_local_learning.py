"""ML-v0.25: source-domain matched local-weather learning.

Reconstruct 2024 train/cal roles, exact report replay, same complete rows
and HGB recipe. The archived 2017 V0.24 panel is evaluation only.
Concurrent observed weather is diagnostic, not deployable reanalysis.
"""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from sklearn.linear_model import LogisticRegression
from scripts import global_visibility as gv
from scripts.weather_only_transfer import load,fit,predict,raw
from scripts.physics_ml_residual import prepare,supported
from scripts.geographic_augmentation import combine
from scripts.physics_ml_local_weather_substitution import decode,substitute,OBS,VARIANTS
from scripts.physics_ml_vertical_geometry_controls import FEATURES
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from scripts.physics_ml_exposure_increment import metrics as site_metrics,gain
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.fresh_global_calendar import blocks
from kiri.transfer_decomposition import auc_parts

VAR=["native","local_thermo","local_all"]
ARCH=["surface","geometry_static"]
FAMILIES=["frozen","recal","matched"]
NAMES=[f"{a}_{m}_{v}" for a in ARCH for m in FAMILIES for v in VAR]
PAIRS=[("matched_native","matched_local_thermo"),("matched_native","matched_local_all"),
       ("frozen_native","frozen_local_thermo"),("frozen_local_thermo","recal_local_thermo"),
       ("recal_local_thermo","matched_local_thermo"),("frozen_native","matched_native"),
       ("recal_native","recal_local_thermo")]

def plan(parent,regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(parent)/"summary.json").read_text())
    if p["status"]!="exploratory_physics_ml_offset_benchmark":raise ValueError("archive identity")
    a,g=load(regional,2024),load(globaltrain,2024)
    meta=json.loads(pathlib.Path(trainplan).read_text())
    ids={str(x["id"]) for x in meta["sites"]}
    if meta["year"]!=2024 or not set(a.STATION)<=ids:raise ValueError("train plan")
    _,_,combined,_=combine(a,g[~g.STATION.isin(ids)])
    d=supported(prepare(combined[combined.nominal_illumination.eq("night")]))
    tr=d[d.split.eq("train")];ca=d[d.split.eq("cal")]
    expected=p["regimes"]["night"]["scopes"]["augmented"]
    if counts(tr)!=expected["train"] or counts(ca)!=expected["cal"]:raise ValueError("source role replay")
    if not d.split.isin(["train","cal"]).all():raise ValueError("invalid split")
    d.time=pd.to_datetime(d.time,utc=True,errors="raise")
    if not d.source_key.eq("2024/"+d.STATION+".csv").all():raise ValueError("source key mismatch")
    cols=KEYS+GEO+["time","source_key","split","fog","day","training_source",
          "surface_t_K","surface_depression_K","wind10_ms","solar_hour_sin","solar_hour_cos","height_offset_m"]
    d=d[cols].copy()
    d.to_csv(out/"source_rows.csv.gz",index=False)
    r=dict(status="fixed_2024_augmented_night_source_rows",train=counts(tr),cal=counts(ca),
           rows=len(d),stations=int(d.STATION.nunique()),rate=float(tr.fog.mean()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

def fetch_one(sid,q):
    key=f"2024/{sid}.csv"
    if not q.source_key.eq(key).all():raise ValueError("source key")
    with gv.session() as s:rawdata=pd.read_csv(io.BytesIO(gv.get(s,gv.BASE+"/"+key).content),dtype=str,low_memory=False)
    d=decode(rawdata,sid,q.slot)
    z=q[KEYS+["time"]+GEO+["fog"]].merge(d,on=KEYS,how="left",validate="one_to_one",suffixes=("","_raw"),indicator=True)
    if not z._merge.eq("both").all() or not z.time.eq(z.time_raw).all():raise ValueError("source report time")
    for k in GEO+["fog"]:
        if not np.allclose(z[k],z[k+"_raw"],rtol=0,atol=1e-10,equal_nan=True):raise ValueError("source replay "+k)
    return z[KEYS+OBS+["obs_depression_K"]]

def acquire(root,shard,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=read(pathlib.Path(root)/"source_rows.csv.gz")
    ids=sorted(d.STATION.unique())[shard::4]
    q=d[d.STATION.isin(ids)]
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(fetch_one,sid,g):(sid,g) for sid,g in q.groupby("STATION")}
        for f in concurrent.futures.as_completed(fs):
            sid,g=fs[f]
            try:
                z=f.result();r=dict(station=sid,status="ok",rows=len(z),complete=int(z[OBS].notna().all(axis=1).sum()))
            except Exception as e:
                z=g[KEYS].copy()
                for k in OBS+["obs_depression_K"]:z[k]=np.nan
                r=dict(station=sid,status="failed",rows=len(z),error=repr(e))
            rows.append(z);ledger.append(r);print(json.dumps(r),flush=True)
    if not rows:raise ValueError("empty acquisition shard")
    z=pd.concat(rows,ignore_index=True)
    if len(z)!=len(q) or z.duplicated(KEYS).any():raise ValueError("source denominator")
    z.to_csv(out/"local_weather.csv.gz",index=False);pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    print(json.dumps(dict(status="source_weather_shard",shard=shard,stations=len(ids),
        verified=sum(x["status"]=="ok" for x in ledger),rows=len(z),complete=int(z[OBS].notna().all(axis=1).sum()))),flush=True)

def fit_models(tr,ca,original):
    models={}
    for a,base in original.items():
        for v in VAR:
            t=substitute(tr,v);c=substitute(ca,v)
            m=fit(t,c,base["features"])
            z=raw(base["model"],c,base["features"])
            rec=LogisticRegression(C=1.).fit(z,c.fog)
            models[f"{a}_frozen_{v}"]=base
            models[f"{a}_recal_{v}"]=dict(model=base["model"],calibrator=rec,features=base["features"])
            models[f"{a}_matched_{v}"]=m
    return models

def predictions(d,models,rate):
    q=d[KEYS].copy()
    for k in NAMES:
        v=next(v for v in VAR if k.endswith("_"+v))
        q[k]=predict(models[k],substitute(d,v))
        q["half_"+k]=.5*q[k]+.5*rate
    if not np.isfinite(q.drop(columns=KEYS).to_numpy(float)).all():raise ValueError("score support")
    return q

def assess(q,sites,prev):
    names=NAMES+["half_"+k for k in NAMES]
    r=dict(counts=counts(q),event_gate=enough(q,30),event={},event_contrasts={},site={},site_contrasts={})
    if not len(q):return r,pd.DataFrame()
    for k in names:
        m=metrics(q.fog,q[k],prev)
        r["event"][k]=dict(auc=m.get("roc_auc"),bss=m.get("brier_skill"),
            within=auc_parts(q,k,"STATION").get("within_auc"))
    pairs=[(pre+a+"_"+x,pre+a+"_"+y) for pre in ("","half_") for a in ARCH for x,y in PAIRS]
    if r["event_gate"]:
        for a,b in pairs:r["event_contrasts"][a+"__"+b]={g:cluster_gain(q,a,b,g) for g in ("STATION","day","block")}
    z=q.groupby("STATION").agg(n=("fog","size"),observed=("fog","mean"),
        **{k:(k,"mean") for k in names}).reset_index()
    z=sites.merge(z,on="STATION",validate="one_to_one")
    if not z.n.eq(z.matched_n).all() or len(z)!=len(sites):raise ValueError("V0.24 site support replay")
    r["site_support"]=dict(sites=len(z),zones=int(z.zone.nunique()),positive=int(z.ref_fog.gt(0).sum()))
    r["site_gate"]=bool(len(z)>=30 and z.zone.nunique()>=5 and z.ref_fog.gt(0).sum()>=5)
    for k in names:r["site"][k]=dict(same_hour=site_metrics(z.observed,z[k]),reference=site_metrics(z.ref_rate,z[k]))
    r["site"]["observed"]=site_metrics(z.ref_rate,z.observed)
    if r["site_gate"]:
        for a,b in pairs:
            r["site_contrasts"][a+"__"+b]={"same_hour":gain(z.assign(observed_rate=z.observed),a,b),
                "reference":gain(z.assign(observed_rate=z.ref_rate),a,b)}
    return r,z

def evaluate(parent,control,old,root,shards,local,target,out):
    parent,control,old,root,shards,local,target,out=map(pathlib.Path,(parent,control,old,root,shards,local,target,out))
    out.mkdir(parents=True,exist_ok=True)
    p=json.loads((parent/"summary.json").read_text());s=json.loads((root/"summary.json").read_text())
    if s["status"]!="fixed_2024_augmented_night_source_rows" or json.loads((local/"summary.json").read_text())["status"]!="retrospective_local_weather_substitution":
        raise ValueError("archive provenance")
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if p["versions"]!=versions:raise ValueError("runtime")
    d=read(root/"source_rows.csv.gz")
    paths=sorted(shards.rglob("local_weather.csv.gz"))
    if len(paths)!=4:raise ValueError("four source shards")
    w=pd.concat([read(x) for x in paths],ignore_index=True)
    if w.duplicated(KEYS).any() or len(w)!=len(d):raise ValueError("weather rows")
    d=d.merge(w,on=KEYS,how="left",validate="one_to_one",indicator=True)
    if not d._merge.eq("both").all():raise ValueError("missing source keys")
    ok=np.isfinite(d[OBS+["obs_depression_K"]].to_numpy(float)).all(axis=1)
    tr=d[d.split.eq("train")&ok].copy();ca=d[d.split.eq("cal")&ok].copy()
    if counts(d[d.split.eq("train")])!=s["train"] or counts(d[d.split.eq("cal")])!=s["cal"]:raise ValueError("source replay")
    coverage={k:float(ok[d.split.eq(k)].mean()) for k in ("train","cal")}
    report=dict(status="blocked_local_source_support",train=counts(tr),cal=counts(ca),coverage=coverage,
        original_train=s["train"],original_cal=s["cal"],groups={},
        warning="2017 target previously inspected. Same-time observed local weather may respond to fog or be assimilated; not forecast or causal attribution. Common complete source weather subset and fixed HGB recipe; no target fitting or ecological release.")
    if not (min(coverage.values())>=.8 and enough(tr,30) and enough(ca,15)):
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return
    c=joblib.load(control/"models.joblib");b=joblib.load(old/"models.joblib")
    original={"surface":c["models"]["surface"],"geometry_static":b["models"]["geometry"]}
    if original["surface"]["features"]!=FEATURES["surface_elev"][:-1] or original["geometry_static"]["features"]!=FEATURES["geometry"]:
        raise ValueError("feature identity")
    rate=float(b["training_rate"])
    if not np.isclose(rate,s["rate"],rtol=0,atol=1e-12):raise ValueError("training rate")
    models=fit_models(tr,ca,original)
    joblib.dump(dict(models=models,rate=rate,versions=versions),out/"models.joblib")
    # Source models fixed before opening 2017 target observations.
    q=read(local/"matched_predictions.csv.gz")
    if (len(q),int(q.fog.sum()),q.STATION.nunique())!=(23192,246,54) or not q.slot.dt.year.eq(2017).all() or q.duplicated(KEYS).any():
        raise ValueError("target archive identity")
    if set(q.STATION)&set(d.STATION) or set(blocks(q.LONGITUDE,q.LATITUDE))&set(blocks(d.LONGITUDE,d.LATITUDE)):
        raise ValueError("source target geometry overlap")
    off=read(target/"site_predictions.csv.gz").set_index("STATION").static_offset_km
    q["height_offset_m"]=q.STATION.map(off)*1000
    h=(q.slot.dt.hour+q.LONGITUDE/15)%24
    q["solar_hour_sin"]=np.sin(2*np.pi*h/24);q["solar_hour_cos"]=np.cos(2*np.pi*h/24)
    z=predictions(q,models,rate)
    q=q.merge(z,on=KEYS,validate="one_to_one")
    for a in ARCH:
        for v in VAR:
            if not np.allclose(q[a+"_"+v],q["half_"+a+"_frozen_"+v],rtol=0,atol=1e-8):
                raise ValueError("V0.24 frozen replay "+a+"_"+v)
    q["day"]=q.slot.dt.strftime("%Y-%m-%d");q["block"]=blocks(q.LONGITUDE,q.LATITUDE)
    s=read(local/"site_substitution.csv.gz")
    prev=p["regimes"]["night"]["reference_prevalence"]
    report["status"]="retrospective_matched_local_weather_learning"
    outputs=[]
    for name,n,m in [("all",54,46),("new_test_block",47,40)]:
        sites=s[s.group.eq(name)].copy()
        if len(sites)!=n or int(sites.eligible.sum())!=m:raise ValueError("V0.24 site denominator")
        # Event all common rows; site summary only fixed eligible sites.
        v=q[q.STATION.isin(sites.STATION)].copy()
        ss=sites[sites.eligible][["STATION","zone","ref_rate","ref_fog","matched_n"]]
        r,t=assess(v,ss,prev)
        report["groups"][name]=r
        primary=[a+"_"+x+"__"+a+"_"+y for a in ARCH for x,y in PAIRS[:5]]
        primary += ["half_"+a+"_"+x+"__half_"+a+"_"+y for a in ARCH for x,y in PAIRS[:5]]
        print(json.dumps(dict(group=name,counts=r["counts"],site_support=r["site_support"],event=r["event"],
            site=r["site"],event_contrasts={k:r["event_contrasts"][k]["STATION"] for k in primary if k in r["event_contrasts"]},
            site_contrasts={k:r["site_contrasts"][k] for k in primary if k in r["site_contrasts"]}),allow_nan=False),flush=True)
        outputs.append(t.assign(group=name))
    pd.concat(outputs,ignore_index=True).to_csv(out/"site_predictions.csv.gz",index=False)
    q[KEYS+GEO+["fog"]+NAMES+["half_"+k for k in NAMES]].to_csv(out/"event_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,ks in [("plan",["parent","regional","globaltrain","trainplan","out"]),
        ("acquire",["root","out"]),("evaluate",["parent","control","old","root","shards","local","target","out"])]:
        a=sub.add_parser(mode)
        for k in ks:a.add_argument("--"+k,required=True)
        if mode=="acquire":a.add_argument("--shard",type=int,required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
