"""Fresh 2019 global outside-region calendar panel; selection is outcome-blind."""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import REGION,inventory
from scripts.satellite_subgrid_audit import solar_regime
from scripts.external_profile_benchmark import counts,enough

YEAR=2019
CAP=10
KEYS=["STATION","slot"]

def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
       for m in range(1,13) for d in (1,8,15,22) for h in (0,6,12,18)])

def outside(lon,lat):
    w,e,s,n=REGION
    return ~((lon>=w)&(lon<=e)&(lat>=s)&(lat<=n))

def blocks(lon,lat):
    return [f"{min(179,int(np.floor(((x+180)%360)/2)))}:{min(89,int(np.floor((y+90)/2)))}" for x,y in zip(lon,lat)]

def zones(lon,lat):
    return [f"{min(5,int(np.floor(((x+180)%360)/60)))}:{min(5,int(np.floor((y+90)/30)))}" for x,y in zip(lon,lat)]

def rank(v):
    return hashlib.sha256(("kiri-v045-site:"+str(v)).encode()).hexdigest()

def choose(h,forbidden_ids,forbidden_blocks):
    h=h.copy()
    h["block"]=blocks(h.LON,h.LAT);h["zone"]=zones(h.LON,h.LAT)
    h=h[outside(h.LON,h.LAT)&~h.id.isin(forbidden_ids)&~h.block.isin(forbidden_blocks)].copy()
    h["elev_class"]=np.where(h["ELEV(M)"]>=500,"high","low")
    h["rank"]=h.id.map(rank)
    # One station per 2-degree block overall; then cap each region/elevation class.
    # No replacement after weather is inspected.
    return h.sort_values("rank").drop_duplicates("block").groupby(["zone","elev_class"],sort=True).head(CAP).copy()

def prior_keys(regional_plan,globaltrain,prior):
    p=json.loads(pathlib.Path(regional_plan).read_text())
    if p["year"]!=2024:raise ValueError("wrong regional plan")
    a=pd.DataFrame(p["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE"})
    use=["STATION","LONGITUDE","LATITUDE"]
    g=pd.read_csv(globaltrain,usecols=use,dtype={"STATION":str})
    q=pd.read_csv(prior,usecols=use,dtype={"STATION":str})
    all0=pd.concat([a[use],g,q],ignore_index=True)
    if not np.isfinite(all0[["LONGITUDE","LATITUDE"]].to_numpy(float)).all():raise ValueError("bad prior station coordinates")
    # Exclude every actual prior observation block as well as station IDs.
    return set(all0.STATION.astype(str)),set(blocks(all0.LONGITUDE,all0.LATITUDE))

def plan(regional_plan,globaltrain,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    banned_ids,banned_blocks=prior_keys(regional_plan,globaltrain,prior)
    with gv.session() as s:
        ids=inventory(s,YEAR)
        h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.id.isin(ids)&h.LAT.between(-90,90)&h.LON.between(-180,180)&h["ELEV(M)"].between(-100,5000)&
        (h.BEGIN<=YEAR*10000+1231)&(h.END>=YEAR*10000+101)].drop_duplicates("id").copy()
    q=choose(h,banned_ids,banned_blocks)
    q["source_key"]=q.id.map(ids)
    fields=["id","LON","LAT","ELEV(M)","block","zone","elev_class","source_key"]
    info=dict(status="outcome_blind_new_global_calendar_plan",year=YEAR,
         candidates=len(h),excluded_station_ids=len(banned_ids),excluded_prior_blocks=len(banned_blocks),
         sites=q[fields].to_dict("records"),schedule=schedule().astype(str).tolist(),
         zone_elevation_cap=CAP,one_site_per_2degree_block=True)
    (out/"plan.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    print(json.dumps(dict(status=info["status"],year=YEAR,candidates=len(h),planned_sites=len(q),
       zones=int(q.zone.nunique()),high_elevation=int(q.elev_class.eq("high").sum()),scheduled_slots=len(schedule())),allow_nan=False))
    if len(q)<100 or q.zone.nunique()<12:raise RuntimeError("insufficient independent global geometry")

def acquire(root,out,shard,nshards=4):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    info=json.loads((pathlib.Path(root)/"plan.json").read_text())
    if info["year"]!=YEAR or not pd.DatetimeIndex(pd.to_datetime(info["schedule"],utc=True)).equals(schedule()):raise ValueError("wrong plan")
    sites=pd.DataFrame(info["sites"]).sort_values("id").iloc[shard::nshards]
    if not len(sites):raise ValueError("empty shard")
    gv.YEAR=YEAR;slots=schedule();frames=[];ledger=[]
    def one(r):
        d,m=gv.process((r["source_key"],r["zone"]))
        d=d[d.STATION.eq(r["id"])&d.slot.isin(slots)&outside(d.LONGITUDE,d.LATITUDE)&
              d.ELEVATION.between(-100,5000)&(d.LATITUDE-r["LAT"]).abs().le(.03)&
              ((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)].copy()
        d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),dtype=str)==r["block"]].copy()
        d["block"]=r["block"];d["zone"]=r["zone"];d["split"]="test";d["heldout_block"]=True
        m.update(station=r["id"],scheduled_rows=len(d));return d,m
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        fs={ex.submit(one,r):r for r in sites.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();frames.append(d)
            except Exception as e:m=dict(status="failed",station=fs[f]["id"],error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not frames:raise RuntimeError("no observation acquisition")
    d=pd.concat(frames,ignore_index=True)
    if d.duplicated(KEYS).any():raise ValueError("duplicate records")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d.to_csv(out/"scheduled.csv.gz",index=False)
    downloaded=sum(m["status"]=="ok" for m in ledger)
    print(json.dumps(dict(shard=shard,planned=len(sites),downloaded=downloaded,available=len(d),labelled=int(d.fog.notna().sum()),fog=int(d.fog.eq(1).sum()))))
    if downloaded<.8*len(sites):raise RuntimeError("insufficient station downloads")

def merge(root,shards,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    paths=sorted(pathlib.Path(shards).rglob("scheduled.csv.gz"))
    if len(paths)!=4:raise ValueError("four fixed shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str},low_memory=False) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.isin(schedule()).all() or set(d.STATION)-{r["id"] for r in p["sites"]}:raise ValueError("wrong panel")
    d["illumination"]=solar_regime(d)
    q=d[d.fog.isin([0,1])].copy()
    d.to_csv(out/"scheduled.csv.gz",index=False);q.to_csv(out/"labelled.csv.gz",index=False)
    (out/"plan.json").write_text(json.dumps(p,indent=2))
    report=dict(status="new_global_calendar_label_support_not_model_skill",year=YEAR,
        planned_sites=len(p["sites"]),planned_slots=len(schedule()),planned_station_slots=len(p["sites"])*len(schedule()),
        available_rows=len(d),unknown_labels=int(d.fog.isna().sum()),labelled=counts(q),available_slots=int(q.slot.nunique()),regimes={})
    for regime,g in q.groupby("illumination"):
        report["regimes"][regime]=dict(counts=counts(g),passes_label_gate=enough(g,30))
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
    if q.slot.nunique()<.8*len(schedule()) or len(q)<1000:raise RuntimeError("insufficient calendar labels")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan")
    for k in ("regional-plan","globaltrain","prior","out"):a.add_argument("--"+k,required=True)
    b=sub.add_parser("acquire");b.add_argument("--root",required=True);b.add_argument("--out",required=True);b.add_argument("--shard",type=int,required=True)
    c=sub.add_parser("merge")
    for k in ("root","shards","out"):c.add_argument("--"+k,required=True)
    a=p.parse_args()
    if a.mode=="plan":plan(a.regional_plan,a.globaltrain,a.prior,a.out)
    elif a.mode=="acquire":acquire(a.root,a.out,a.shard)
    else:merge(a.root,a.shards,a.out)
