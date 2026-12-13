"""V0.58: outcome-blind, geographically new 2018 mountain validation panel."""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import inventory
from scripts.fresh_global_calendar import blocks,zones,outside,prior_keys
from scripts.satellite_subgrid_audit import solar_regime
from scripts.external_profile_benchmark import counts,enough
YEAR=2018
KEYS=["STATION","slot"]
CAP={"high1500":12,"mid500":6,"low500":3}

def schedule():
    # Fixed before archive acquisition. More dates than the 2019 sparse panel.
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
        for m in range(1,13) for d in (1,4,8,12,15,19,22,26) for h in (0,6,12,18)])

def exclude(regional,globaltrain,prior,plans):
    ids,banned=prior_keys(regional,globaltrain,prior)
    paths=[pathlib.Path(plans)/k/"plan.json" for k in ("primary2019","mountain2019","calendar2020","regional2022")]
    if not all(p.is_file() for p in paths):raise ValueError("four prior station plans required")
    for p in paths:
        z=pd.DataFrame(json.loads(p.read_text())["sites"])
        if not {"id","LAT","LON"}<=set(z):raise ValueError("invalid prior plan "+str(p))
        ids.update(z.id.astype(str));banned.update(blocks(z.LON,z.LAT))
    p=pathlib.Path(plans)/"pairs2021"/"station_plan.csv"
    z=pd.read_csv(p,dtype={"id":str})
    if len(z)!=240:raise ValueError("wrong 2021 plan")
    ids.update(z.id);banned.update(blocks(z.LON,z.LAT))
    return ids,banned

def choose(h,ids,banned):
    q=h.copy()
    q["block"]=blocks(q.LON,q.LAT);q["zone"]=zones(q.LON,q.LAT)
    q=q[outside(q.LON,q.LAT)&~q.id.isin(ids)&~q.block.isin(banned)].copy()
    q["elev_class"]=np.select([q["ELEV(M)"].ge(1500),q["ELEV(M)"].ge(500)],["high1500","mid500"],default="low500")
    q["rank"]=q.id.map(lambda s:hashlib.sha256(("kiri-v058-2018:"+s).encode()).hexdigest())
    # High mountains deliberately oversampled. One block overall, allocating
    # high, mid, then low strata before observing any weather or label.
    selected=[];used=set()
    for band,cap in CAP.items():
        z=q[q.elev_class.eq(band)&~q.block.isin(used)].sort_values("rank").drop_duplicates("block")
        z=z.groupby("zone",sort=True).head(cap).copy()
        selected.append(z);used.update(z.block)
    return pd.concat(selected,ignore_index=True).sort_values("id")

def plan(regional,globaltrain,prior,plans,models,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    r=json.loads((pathlib.Path(models)/"summary.json").read_text())
    if r["status"]!="exploratory_extended_point_height_models" or not (pathlib.Path(models)/"point_models.joblib").is_file():
        raise ValueError("missing frozen V0.56 candidate")
    ids,banned=exclude(regional,globaltrain,prior,plans)
    with gv.session() as s:
        inv=inventory(s,YEAR)
        h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.id.isin(inv)&h.LAT.between(-90,90)&h.LON.between(-180,180)&h["ELEV(M)"].between(-100,5000)&
        (h.BEGIN<=20181231)&(h.END>=20180101)].drop_duplicates("id")
    q=choose(h,ids,banned)
    if q.block.duplicated().any() or set(q.id)&ids or set(q.block)&banned:raise ValueError("geographic leakage")
    q["source_key"]=q.id.map(inv)
    fields=["id","LAT","LON","ELEV(M)","block","zone","elev_class","source_key"]
    p=dict(year=YEAR,model_run=49057253506,model_artifact=16652865047,
           prior_ids_excluded=len(ids),prior_blocks_excluded=len(banned),
           sites=q[fields].to_dict("records"),schedule=schedule().astype(str).tolist(),
           design="metadata-only, high1500 first, one site per two-degree block, capped per geographic zone/elevation stratum")
    (out/"plan.json").write_text(json.dumps(p,indent=2,allow_nan=False))
    q[fields].to_csv(out/"station_plan.csv",index=False)
    r=dict(status="fresh_2018_mountain_metadata_plan",planned=len(q),zones=int(q.zone.nunique()),slots=len(schedule()),
           elevation={k:int(v) for k,v in q.elev_class.value_counts().items()},planned_rows=len(q)*len(schedule()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if len(q)<100 or q.elev_class.eq("high1500").sum()<20:raise RuntimeError("insufficient new mountain geometry; no substitutions")

def acquire(root,out,shard,nshards=4):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    if p["year"]!=YEAR or not pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).equals(schedule()):raise ValueError("calendar changed")
    sites=pd.DataFrame(p["sites"]).sort_values("id").iloc[shard::nshards]
    gv.YEAR=YEAR;rows=[];ledger=[]
    def one(r):
        q,m=gv.process((r["source_key"],r["zone"]))
        q=q[q.STATION.eq(r["id"])&q.slot.isin(schedule())&outside(q.LONGITUDE,q.LATITUDE)&
            q.ELEVATION.between(-100,5000)&(q.ELEVATION-r["ELEV(M)"]).abs().le(100)&
            (q.LATITUDE-r["LAT"]).abs().le(.03)&((q.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)].copy()
        q=q[np.asarray(blocks(q.LONGITUDE,q.LATITUDE),dtype=str)==r["block"]].copy()
        q["block"]=r["block"];q["zone"]=r["zone"];q["planned_elevation_band"]=r["elev_class"]
        m.update(station=r["id"],scheduled_rows=len(q));return q,m
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(one,r):r for r in sites.to_dict("records")}
        for f in concurrent.futures.as_completed(tasks):
            try:q,m=f.result();rows.append(q)
            except Exception as e:m=dict(status="failed",station=tasks[f]["id"],error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no actual observation archives")
    q=pd.concat(rows,ignore_index=True)
    if q.duplicated(KEYS).any():raise ValueError("duplicate report")
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    q.to_csv(out/"scheduled.csv.gz",index=False)
    r=dict(status="new_2018_mountain_reports",shard=shard,planned=len(sites),downloaded=sum(m["status"]=="ok" for m in ledger),
          rows=len(q),known=int(q.fog.notna().sum()),fog=int(q.fog.eq(1).sum()))
    print(json.dumps(r))
    if r["downloaded"]<.8*len(sites):raise RuntimeError("archive support gate")

def audit(root,shards,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    paths=sorted(pathlib.Path(shards).rglob("scheduled.csv.gz"))
    if len(paths)!=4:raise ValueError("four shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str},low_memory=False) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.isin(schedule()).all() or set(d.STATION)-{r["id"] for r in p["sites"]} or not d.fog.dropna().isin([0,1]).all():raise ValueError("invalid frozen panel")
    d["illumination"]=solar_regime(d)
    d["elevation_band"]=np.select([d.ELEVATION.ge(1500),d.ELEVATION.ge(500)],["high1500","mid500"],default="low500")
    q=d[d.fog.isin([0,1])].copy()
    q["split"]="test"
    d.to_csv(out/"scheduled.csv.gz",index=False);q.to_csv(out/"labelled.csv.gz",index=False)
    (out/"plan.json").write_text(json.dumps(p,indent=2))
    def stat(g):
        return dict(counts=counts(g),gate=enough(g,30),explicit_weather_code=counts(g[g.weather_code_available.eq(True)]))
    r=dict(status="fresh_2018_mountain_label_support_not_model_skill",planned_sites=len(p["sites"]),planned_rows=len(p["sites"])*len(schedule()),
           observed=len(d),known=len(q),fog=int(q.fog.sum()),available_slots=int(d.slot.nunique()),groups={})
    for regime,g in q.groupby("illumination"):
        r["groups"][regime]={"all":stat(g),**{k:stat(z) for k,z in g.groupby("elevation_band")}}
    r["warning"]="Fresh year and disjoint known prior station IDs/blocks for V0.56 candidate; not all archives globally exhaustive. High-elevation oversampling, missing/ambiguous labels retained; no area-representative prevalence. Label-only gate before ERA5 collocation, no score selection, no accuracy claim."
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False));print(json.dumps(r,allow_nan=False))
    if d.slot.nunique()<.8*len(schedule()) or not len(q):raise RuntimeError("calendar acquisition gate")

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for m,fields in [("plan",["regional","globaltrain","prior","plans","models","out"]),("acquire",["root","out"]),("audit",["root","shards","out"])]:
        a=sub.add_parser(m)
        for f in fields:a.add_argument("--"+f,required=True)
        if m=="acquire":a.add_argument("--shard",type=int,required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
