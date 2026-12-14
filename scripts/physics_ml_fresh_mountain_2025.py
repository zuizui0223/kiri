"""V0.30: frozen dense exposure validation in a new 2025 mountain panel.

Metadata-only selection, exact source/test block exclusion. Coverage and
positive-site gate before weather retrieval. All models frozen in V0.27.
"""
import argparse,concurrent.futures,hashlib,io,json,os,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts import physics_ml_fresh_2018 as base
from scripts.satellite_station_panel import inventory
from scripts.fresh_global_calendar import blocks,zones,outside
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO,EVENT
from scripts.physics_ml_dense_reference_transfer import hours,ref_summary,FS
from scripts.physics_ml_dense_reference_influence import fixed_predict,assess,compact,MODES
from scripts.physics_ml_exposure_increment import metrics
from kiri.satellite_metrics import solar_elevation

YEAR=2025
CAP={2:24,1:8,0:6}
def frame(p):
    base.YEAR=YEAR
    return base.query_frame(p)

def choose(h,ids,bb):
    q=h.copy()
    q["block"]=blocks(q.LON,q.LAT);q["zone"]=zones(q.LON,q.LAT)
    q=q[outside(q.LON,q.LAT)&~q.id.isin(ids)&~q.block.isin(bb)].copy()
    q["band"]=np.select([q["ELEV(M)"].ge(1500),q["ELEV(M)"].ge(500)],[2,1],default=0)
    q["rank"]=q.id.map(lambda x:hashlib.sha256(("kiri-ml-v030-2025:"+x).encode()).hexdigest())
    q=q.sort_values(["band","rank"],ascending=[False,True]).drop_duplicates("block")
    q["cap"]=q.band.map(CAP)
    return q[q.groupby(["zone","band"]).cumcount()<q.cap].copy()

def gate(q,positive=True):
    return bool(len(q)>=30 and q.zone.nunique()>=5 and (not positive or q.ref_fog.gt(0).sum()>=5))

def output_flag(flag):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("proceed="+str(flag).lower()+"\n")

def plan(previous,prior2017,train,frozen,out):
    import joblib
    previous,prior2017,train,frozen,out=map(pathlib.Path,(previous,prior2017,train,frozen,out))
    out.mkdir(parents=True,exist_ok=True)
    b=joblib.load(frozen/"site_models.joblib")
    if b["source_year"]!=2019 or b["source_sites"]!=93 or b["features"]!=FS:raise ValueError("source model identity")
    ids=set(b["source_ids"]);bb=set(b["source_blocks"])
    for year,n in [(2019,520),(2018,357),(2016,288)]:
        p=json.loads((previous/str(year)/"plan.json").read_text())
        if p["year"]!=year or len(p["sites"])!=n:raise ValueError("prior metadata")
        q=pd.DataFrame(p["sites"]);ids.update(q.id.astype(str));bb.update(blocks(q.LON,q.LAT))
        ids.update(map(str,p.get("excluded_ids",[])));bb.update(p.get("excluded_blocks",[]))
    p=json.loads((prior2017/"plan.json").read_text())
    if p["year"]!=2017 or len(p["sites"])!=389:raise ValueError("2017 prior plan")
    q=pd.DataFrame(p["sites"]);ids.update(q.id.astype(str));bb.update(blocks(q.LON,q.LAT))
    t=pd.read_csv(train/"source_rows.csv.gz",usecols=["STATION","LATITUDE","LONGITUDE"],dtype={"STATION":str})
    if len(t)!=16266 or t.STATION.nunique()!=425:raise ValueError("2024 source identity")
    ids.update(t.STATION);bb.update(blocks(t.LONGITUDE,t.LATITUDE))
    with gv.session() as s:
        inv=inventory(s,YEAR)
        h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    old=h[h.id.isin(ids)&h.LAT.between(-90,90)&h.LON.between(-180,180)]
    bb.update(blocks(old.LON,old.LAT))
    h=h[h.id.isin(inv)&h.LAT.between(-90,90)&h.LON.between(-180,180)&h["ELEV(M)"].between(-100,5000)&
        (h.BEGIN<=20250101)&(h.END>=20251231)].drop_duplicates("id").copy()
    q=choose(h,ids,bb);q["source_key"]=q.id.map(inv)
    base.YEAR=YEAR
    p=dict(status="fixed_2025_mountain_reference_plan",year=YEAR,schedule=base.schedule().astype(str).tolist(),
        excluded_ids=sorted(ids),excluded_blocks=sorted(bb),caps=CAP,
        sites=q[["id","LAT","LON","ELEV(M)","block","zone","band","source_key"]].to_dict("records"))
    (out/"plan.json").write_text(json.dumps(p,indent=2,allow_nan=False))
    high=q[q.band.eq(2)]
    proceed=gate(high,False)
    report=dict(status=p["status"],inventory=len(inv),metadata_full_year=len(h),planned=len(q),
        zones=int(q.zone.nunique()),high1500=len(high),high_zones=int(high.zone.nunique()),
        band_counts={str(k):int(v) for k,v in q.band.value_counts().items()},excluded_ids=len(ids),
        excluded_blocks=len(bb),gate=proceed)
    if len(q):
        f=frame(p)
        if set(f.STATION)&ids or set(f.block)&bb or f.STATION.nunique()!=len(q):raise ValueError("geometry or calendar")
        f.assign(fog=np.nan).to_csv(out/"queries.csv.gz",index=False)
        report["night_slots"]=len(f)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    output_flag(proceed)

def acquire(root,shard,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text());f=frame(p)
    by={k:g for k,g in f.groupby("STATION")}
    h=hours(YEAR);days=pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).normalize().unique()
    s=pd.DataFrame(p["sites"]).sort_values("id").iloc[shard::4]
    gv.YEAR=YEAR
    def one(r):
        sid=str(r["id"]);d,m=gv.process((r["source_key"],r["zone"]))
        d=d[d.STATION.eq(sid)].copy()
        if d.duplicated(KEYS).any():raise ValueError("duplicate reports")
        ok=(d.LATITUDE-r["LAT"]).abs().le(.001)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.001)&(d.ELEVATION-r["ELEV(M)"]).abs().le(10)
        ok &= solar_elevation(d.slot.dt,d.LONGITUDE,d.LATITUDE)<=-5
        ix=h.get_indexer(d.slot)
        if (ix<0).any():raise ValueError("annual hour lattice")
        v=np.full(len(h),np.nan);v[ix]=d.fog.where(ok).to_numpy(float)
        a=by[sid];si=h.get_indexer(a.slot)
        if (si<0).any():raise ValueError("sample lattice")
        obs=v[si];k=int(np.isfinite(obs).sum());fg=int(np.nansum(obs))
        z=dict(STATION=sid,zone=r["zone"],block=r["block"],band=int(r["band"]),status="ok",
            sample_n=len(si),sample_known=k,sample_fog=fg,sample_rate=fg/k if k else np.nan,
            **ref_summary(h,v,r["LON"],r["LAT"],days))
        return z
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for fu in concurrent.futures.as_completed(fs):
            r=fs[fu]
            try:z=fu.result()
            except Exception as e:z=dict(STATION=r["id"],zone=r["zone"],block=r["block"],band=int(r["band"]),status="failed",error=repr(e),ref_ok=False)
            rows.append(z)
    q=pd.DataFrame(rows)
    if len(q)!=len(s) or q.STATION.duplicated().any():raise ValueError("acquisition denominator")
    q.to_csv(out/"reference_sites.csv.gz",index=False)
    a=q[q.ref_ok.eq(True)]
    print(json.dumps(dict(shard=shard,planned=len(q),retrieved=int(q.status.eq("ok").sum()),
        dense=len(a),dense_high1500=int(a.band.eq(2).sum()))),flush=True)

def reference_gate(root,refs,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    paths=sorted(pathlib.Path(refs).rglob("reference_sites.csv.gz"))
    if len(paths)!=4:raise ValueError("four reference shards")
    d=pd.concat([read(x) for x in paths],ignore_index=True)
    q=pd.DataFrame(p["sites"]).rename(columns={"id":"STATION"})
    if d.STATION.duplicated().any() or set(d.STATION)!=set(q.STATION):raise ValueError("reference identity")
    x=d.merge(q[["STATION","zone","block","band"]],on="STATION",validate="one_to_one",suffixes=("","_plan"))
    for k in ("zone","block","band"):
        if not x[k].eq(x[k+"_plan"]).all():raise ValueError("reference geometry")
    a=d[d.status.eq("ok")&d.ref_ok.eq(True)];high=a[a.band.eq(2)]
    proceed=bool(d.status.eq("ok").mean()>=.8 and gate(high))
    r=dict(status="fresh_mountain_reference_support",planned=len(d),retrieved=int(d.status.eq("ok").sum()),
        dense=len(a),dense_zones=int(a.zone.nunique()),dense_high1500=len(high),
        high_zones=int(high.zone.nunique()),high_positive=int(high.ref_fog.gt(0).sum()),gate=proceed,
        band_counts={str(k):int(v) for k,v in a.band.value_counts().items()})
    d.to_csv(out/"reference_sites.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    output_flag(proceed)

def evaluate(parent,control,old,context,frozen,root,refs,surface,out):
    import joblib,scipy,sklearn,xgboost as xgb
    from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
    from scripts.physics_ml_height_offset_intervention import intervention
    from scripts.physics_ml_residual import prepare,supported,apply_cal,prior_margin
    from scripts.weather_only_transfer import predict
    from scripts.physics_ml_static_context_calibration import calibration_features,score
    from scripts.physics_ml_exposure_increment import summarize,WEATHER,RAW
    parent,control,old,context,frozen,root,refs,out=map(pathlib.Path,(parent,control,old,context,frozen,root,refs,out))
    out.mkdir(parents=True,exist_ok=True)
    p=json.loads((root/"plan.json").read_text());f=frame(p)
    b=joblib.load(old/"models.joblib");c=joblib.load(control/"models.joblib")
    cal=joblib.load(context/"calibrators.joblib");frozen_b=joblib.load(frozen/"site_models.joblib")
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if json.loads((parent/"summary.json").read_text())["versions"]!=ver or cal["versions"]!=ver or b["features"]!=FEATURES:
        raise ValueError("frozen runtime")
    if frozen_b["source_year"]!=2019 or frozen_b["source_sites"]!=93 or frozen_b["features"]!=FS:
        raise ValueError("frozen site identity")
    if set(f.STATION)&(set(frozen_b["source_ids"])|set(p["excluded_ids"])) or set(f.block)&(set(frozen_b["source_blocks"])|set(p["excluded_blocks"])):
        raise ValueError("geographic overlap")
    orig=joblib.load(parent/"models.joblib")["night"]["augmented"]
    w=read(surface)
    if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("weather not label-free")
    ck=w[KEYS+GEO].merge(f[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(ck[k],ck[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("weather geometry")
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
    fs=sorted(set(sum(FS.values(),[])))
    ok=x.weather_coverage.ge(.8)&np.isfinite(x[fs].to_numpy(float)).all(axis=1)
    # Compute fixed scores before joining reference outcomes.
    tables={m:fixed_predict(x[ok].copy(),frozen_b,m) for m in MODES} if ok.any() else {}
    r=read(refs/"reference_sites.csv.gz")
    if r.STATION.duplicated().any() or set(r.STATION)!=set(x.STATION):raise ValueError("reference identity")
    meta=json.loads((refs/"summary.json").read_text())
    if not meta["gate"]:raise ValueError("reference gate")
    report=dict(status="new_2025_mountain_dense_reference_transfer",planned=len(x),
        weather_supported=int(ok.sum()),groups={},warning="Frozen V0.27 predictors and models, new 2025 historical year and disjoint listed station/blocks. Dense reference is conditional observed night report rate outside the sampled dates. Coverage screening is explicit; no model fitting, global raster certification or ecological response claim.")
    rows=[]
    for m,t in tables.items():
        t=t.merge(r,on=["STATION","zone","block"],validate="one_to_one")
        t=t[t.status.eq("ok")&t.ref_ok.eq(True)].copy()
        for name,g in [("all",t),("high1500",t[t.ELEVATION.ge(1500)]),("mid500",t[t.ELEVATION.between(500,1499.999999)]),("low500",t[t.ELEVATION.lt(500)])]:
            key=m+":"+name
            info=dict(sites=len(g),zones=int(g.zone.nunique()),positive=int(g.ref_fog.gt(0).sum()),gate=gate(g))
            if info["gate"]:
                v=assess(g);info.update(compact(v));report["groups"][key]=dict(**v,gate=True)
                o=g[g.sample_known.ge(30)]
                if len(o):info["observed_sample"]=dict(sites=len(o),**metrics(o.ref_rate,o.sample_rate))
                rows.append(g.assign(group=key))
            else:report["groups"][key]=info
            print(json.dumps(dict(group=key,**info),allow_nan=False),flush=True)
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"fixed_predictions.csv.gz",index=False)
    x.to_csv(out/"weather_predictors.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],planned=report["planned"],weather_supported=report["weather_supported"])),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,ks in [("plan",["previous","prior2017","train","frozen","out"]),
        ("acquire",["root","out"]),("reference_gate",["root","refs","out"]),
        ("evaluate",["parent","control","old","context","frozen","root","refs","surface","out"])]:
        a=sub.add_parser(mode)
        for k in ks:a.add_argument("--"+k,required=True)
        if mode=="acquire":a.add_argument("--shard",type=int,choices=range(4),required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
