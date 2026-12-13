"""V0.27: dense-reference exposure training, frozen before distinct target years.

Use exactly V0.20 meteorological summaries; do not refit event learners.
Acquire full station-year labels only, on existing frozen metadata.
"""
import argparse,concurrent.futures,json,pathlib,os
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from scripts.physics_ml_exposure_static_controls import MODELS
from scripts.physics_ml_exposure_increment import ALPHA,enough,metrics,gain
from scripts.physics_ml_exposure_bounds_audit import sensitivity,pair_order,rate_bounds
from scripts.fresh_global_calendar import blocks,outside
from kiri.satellite_metrics import solar_elevation

COUNTS={2019:(520,45019,16570,155),2018:(357,30960,13908,205),2016:(288,25250,10891,98)}
CANDIDATES=["rich","rich_offset","offset_half_surface","offset_half_cal_signed_offset",
            "offset_half_geometry_static","offset_half_full"]
FS={k:MODELS[k] for k in CANDIDATES}
PAIRS=[("rich","rich_offset"),("rich_offset","offset_half_surface"),
       ("offset_half_surface","offset_half_geometry_static"),
       ("offset_half_surface","offset_half_cal_signed_offset"),
       ("offset_half_geometry_static","offset_half_full"),
       ("offset_half_cal_signed_offset","offset_half_full")]

def hours(year):
    return pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")

def ref_summary(h,v,lon,lat,days):
    mask=(solar_elevation(h,lon,lat)<=-5)&~h.normalize().isin(days)
    n=int(mask.sum());known=int(np.isfinite(v[mask]).sum());fg=int(np.nansum(v[mask]))
    months=sum(bool(m.any() and np.isfinite(v[m]).mean()>=.5)
        for m in (mask&(h.month==i) for i in range(1,13)))
    return dict(ref_n=n,ref_known=known,ref_fog=fg,ref_rate=fg/known if known else np.nan,
        ref_coverage=known/n if n else 0.,ref_months=int(months),
        ref_ok=bool(n and known/n>=.7 and months>=10))

def plan(source,plan2019,plan2018,plan2016,labels2019,labels2018,labels2016,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    source=pathlib.Path(source)
    if json.loads((source/"summary.json").read_text())["status"]!="retrospective_exposure_increment_beyond_static_geometry":raise ValueError("source archive")
    a=read(source/"site_predictors.csv.gz")
    if len(a)!=1165 or a.duplicated(["year","STATION"]).any():raise ValueError("predictor identity")
    for year,pr,lab in [(2019,plan2019,labels2019),(2018,plan2018,labels2018),(2016,plan2016,labels2016)]:
        p=json.loads((pathlib.Path(pr)/"plan.json").read_text())
        n,slots,known,fg=COUNTS[year]
        if p["year"]!=year or len(p["sites"])!=n:raise ValueError("metadata year")
        x=a[a.year.eq(year)].copy()
        s=pd.DataFrame(p["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
        if s.STATION.duplicated().any() or s.block.duplicated().any() or not s.source_key.eq(str(year)+"/"+s.STATION+".csv").all():raise ValueError("metadata identity")
        z=x.merge(s[["STATION"]+GEO+["block","zone"]],on="STATION",validate="one_to_one",suffixes=("","_plan"))
        if len(z)!=n:raise ValueError("predictor keys")
        for k in GEO:
            if not np.allclose(z[k],z[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("predictor geometry")
        for k in ("block","zone"):
            if not z[k].eq(z[k+"_plan"]).all():raise ValueError("geographic key")
        f=read(lab)
        if year==2018:f=f[f.scope.eq("augmented")].copy()
        if (len(f),f.STATION.nunique(),int(f.fog.notna().sum()),int(f.fog.sum()))!=(slots,n,known,fg) or f.duplicated(KEYS).any():
            raise ValueError("sparse label identity")
        if not f.slot.dt.year.eq(year).all() or not f.fog.dropna().isin([0,1]).all():raise ValueError("sparse year")
        days=pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).normalize().unique()
        if len(days)!=48 or not f.slot.dt.normalize().isin(days).all():raise ValueError("sparse day identity")
        q=out/str(year);q.mkdir(exist_ok=True)
        (q/"plan.json").write_text(json.dumps(p,indent=2))
        # Preserve fixed sparse labels only for archive replay and sparse-fit control.
        f[KEYS+["fog"]].to_csv(q/"sparse_labels.csv.gz",index=False)
        cols=["STATION","year","block","zone"]+GEO+["weather_coverage","matched_n","observed_rate"]+sorted(set(sum(FS.values(),[])))
        x[cols].to_csv(q/"predictors.csv.gz",index=False)
        print(json.dumps(dict(year=year,sites=n,slots=slots,known=known,fog=fg)),flush=True)
    for y in (2016,2018):
        s=a[a.year.eq(2019)];t=a[a.year.eq(y)]
        if set(s.STATION)&set(t.STATION) or set(s.block)&set(t.block):raise ValueError("source target geography")

def acquire(root,year,shard,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);root=pathlib.Path(root)/str(year)
    p=json.loads((root/"plan.json").read_text());f=read(root/"sparse_labels.csv.gz")
    by={k:g for k,g in f.groupby("STATION")}
    h=hours(year);days=pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).normalize().unique()
    s=pd.DataFrame(p["sites"]).sort_values("id").iloc[shard::4]
    gv.YEAR=year
    def one(r):
        sid=str(r["id"]);d,m=gv.process((r["source_key"],r["zone"]))
        d=d[d.STATION.eq(sid)].copy()
        if d.duplicated(KEYS).any():raise ValueError("duplicate annual rows")
        ok=(d.LATITUDE-r["LAT"]).abs().le(.001)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.001)&(d.ELEVATION-r["ELEV(M)"]).abs().le(10)
        ok &= solar_elevation(d.slot.dt,d.LONGITUDE,d.LATITUDE)<=-5
        if year==2019:ok &= outside(d.LONGITUDE,d.LATITUDE)&(np.asarray(blocks(d.LONGITUDE,d.LATITUDE),str)==r["block"])
        ix=h.get_indexer(d.slot)
        if (ix<0).any():raise ValueError("annual lattice")
        v=np.full(len(h),np.nan);v[ix]=d.fog.where(ok).to_numpy(float)
        a=by[sid];si=h.get_indexer(a.slot)
        if (si<0).any() or not np.allclose(v[si],a.fog,rtol=0,atol=0,equal_nan=True):raise ValueError("sparse exact label replay")
        return dict(STATION=sid,year=year,block=r["block"],zone=r["zone"],status="ok",
            sparse_replayed=len(a),**ref_summary(h,v,r["LON"],r["LAT"],days))
    rows=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for fut in concurrent.futures.as_completed(fs):
            r=fs[fut]
            try:z=fut.result()
            except Exception as e:z=dict(STATION=r["id"],year=year,block=r["block"],zone=r["zone"],status="failed",error=repr(e),ref_ok=False)
            rows.append(z)
            print(json.dumps(z,allow_nan=True),flush=True)
    q=pd.DataFrame(rows)
    if len(q)!=len(s) or q.STATION.duplicated().any():raise ValueError("acquisition denominator")
    q.to_csv(out/"reference_sites.csv.gz",index=False)
    print(json.dumps(dict(year=year,shard=shard,planned=len(q),replayed=int(q.status.eq("ok").sum()),dense=int(q.ref_ok.sum()))),flush=True)

def join(root,refs,year):
    x=read(pathlib.Path(root)/str(year)/"predictors.csv.gz")
    paths=sorted(pathlib.Path(refs).rglob("reference_sites.csv.gz"))
    if len(paths)!=4:raise ValueError("four reference shards")
    r=pd.concat([read(p) for p in paths],ignore_index=True)
    if r.STATION.duplicated().any() or not r.year.eq(year).all() or set(r.STATION)!=set(x.STATION):raise ValueError("reference keys")
    z=x.merge(r,on=["STATION","year","block","zone"],validate="one_to_one")
    if len(z)!=COUNTS[year][0]:raise ValueError("reference geometry")
    z["eligible"]=z.status.eq("ok")&z.ref_ok.eq(True)&z.weather_coverage.ge(.8)&np.isfinite(z[sorted(set(sum(FS.values(),[])))].to_numpy(float)).all(axis=1)
    z["sparse_rate"]=z.observed_rate
    z["observed_rate"]=z.ref_rate
    return z

def freeze(root,refs,out):
    import joblib
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=join(root,refs,2019)
    t=a[a.eligible&a.matched_n.ge(30)&a.sparse_rate.notna()].copy()
    report=dict(status="dense_source_support",planned=len(a),replayed=int(a.status.eq("ok").sum()),
        eligible=len(t),zones=int(t.zone.nunique()),positive=int(t.ref_fog.gt(0).sum()),gate=False)
    def fit(d):
        if not enough(d) or d.sparse_rate.gt(0).sum()<5:return None
        m={}
        for target in ("dense","sparse"):
            y=d.observed_rate if target=="dense" else d.sparse_rate
            for k,fs in FS.items():
                r=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
                r.fit(d[fs],np.sqrt(y));m[target+"_"+k]=r
        return m
    m=fit(t)
    if m is not None and report["replayed"]>=.8*len(a):
        by={zone:fit(t[~t.zone.eq(zone)]) for zone in sorted(t.zone.unique())}
        report["gate"]=True
        joblib.dump(dict(models=m,byzone=by,features=FS,source_ids=a.STATION.tolist(),source_blocks=a.block.tolist(),
            source_sites=len(t),source_year=2019),out/"site_models.joblib")
    a.to_csv(out/"source_reference.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"],"a") as f:f.write("proceed="+str(report["gate"]).lower()+"\n")

def evaluate(root,refs,frozen,year,out):
    import joblib
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    b=joblib.load(pathlib.Path(frozen)/"site_models.joblib")
    if b["features"]!=FS or b["source_year"]!=2019:raise ValueError("frozen source")
    a=join(root,refs,year)
    if set(a.STATION)&set(b["source_ids"]) or set(a.block)&set(b["source_blocks"]):raise ValueError("source overlap")
    z=a[a.eligible].copy()
    report=dict(status="dense_reference_transfer",year=year,planned=len(a),replayed=int(a.status.eq("ok").sum()),
        eligible=len(z),zones=int(z.zone.nunique()),positive=int(z.ref_fog.gt(0).sum()),groups={},
        warning="Sparse predictor weather and sparse label outcomes inspected before V0.27; new dense disjoint reference labels. Fixed event predictors, source-only ridge, source sparse-vs-dense fit matched sites. No biological or annual physical fog claim.")
    tabs=[]
    for mode,exclude in [("all_source",False),("exclude_target_zone",True)]:
        q=z.copy();r=dict(gate=False,models={},contrasts={})
        if enough(q) and report["replayed"]>=.8*len(a):
            for k in b["models"]:q[k]=np.nan
            good=True
            for zone in sorted(q.zone.unique()) if exclude else [None]:
                m=b["byzone"].get(zone,b["models"]) if exclude else b["models"]
                if m is None:good=False;break
                ix=q.zone.eq(zone) if exclude else pd.Series(True,index=q.index)
                for k,obj in m.items():
                    fs=FS[k.split("_",1)[1]]
                    q.loc[ix,k]=np.clip(obj.predict(q.loc[ix,fs]),0,1)**2
            if good:
                r["gate"]=True
                q["observed_fog"]=q.ref_fog;q["known_n"]=q.ref_known;q["n"]=q.ref_n
                lo,hi=rate_bounds(q.observed_fog,q.known_n,q.n)
                for k in b["models"]:r["models"][k]=metrics(q.ref_rate,q[k])
                for x,y in [("sparse_"+k,"dense_"+k) for k in CANDIDATES]+[
                        (pre+x,pre+y) for pre in ("dense_","sparse_") for x,y in PAIRS]:
                    v=gain(q,x,y);v["missingness"]=sensitivity(q,x,y,np.ones(len(q)));v["orders"]=pair_order(q[x],q[y],lo,hi)
                    r["contrasts"][x+"__"+y]=v
                tabs.append(q.assign(mode=mode))
        report["groups"][mode]=r
        print(json.dumps(dict(year=year,mode=mode,eligible=len(q),gate=r["gate"],models=r["models"],
             contrasts={k:{"gain":v["gain"],"interval":v["interval"],"missing_lower":v["missingness"]["bounds"]["1.0"]["lower"]} for k,v in r["contrasts"].items()}),allow_nan=False),flush=True)
    a.to_csv(out/"reference_sites.csv.gz",index=False)
    if tabs:pd.concat(tabs,ignore_index=True).to_csv(out/"transfer_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,ks in [("plan",["source","plan2019","plan2018","plan2016","labels2019","labels2018","labels2016","out"]),
        ("acquire",["root","out"]),("freeze",["root","refs","out"]),("evaluate",["root","refs","frozen","out"])]:
        a=sub.add_parser(mode)
        for k in ks:a.add_argument("--"+k,required=True)
        if mode in ("acquire","evaluate"):a.add_argument("--year",type=int,choices=[2016,2018,2019],required=True)
        if mode=="acquire":a.add_argument("--shard",type=int,choices=range(4),required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
