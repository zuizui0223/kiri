"""V0.45: new 2019 station/year/block holdout, selected without fog labels."""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import inventory,REGION
from scripts.environmental_support_audit import station_blocks
YEAR=2019
def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
        for m in range(1,13) for d in (1,8,15,22) for h in (0,6,12,18)])
def block(x,y):
    return f"{int(np.floor((x+180)/2))}:{int(np.floor((y+90)/2))}"
def plans(root):
    ids=set()
    for p in pathlib.Path(root).rglob("plan.json"):
        d=json.loads(p.read_text())
        for v in d.get("sites",[]):ids.add(str(v["id"]))
        for v in d.get("selected",[]):ids.add(str(v[0]).split("/")[-1].split(".")[0])
    for p in pathlib.Path(root).rglob("station_plan.csv"):
        ids.update(pd.read_csv(p,usecols=["id"],dtype=str).id)
    return ids
def plan(prior,regional,globaltrain,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ids0=plans(prior)
    if len(ids0)<500:raise ValueError("prior plans incomplete")
    fit=pd.concat([pd.read_csv(p,usecols=["STATION","LONGITUDE","LATITUDE"],dtype={"STATION":str})
                   for p in (regional,globaltrain)],ignore_index=True)
    forbidden=ids0|set(fit.STATION);blocks=set(station_blocks(fit).support_block)
    with gv.session() as s:
        inv=inventory(s,YEAR);h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.id.isin(inv)&~h.id.isin(forbidden)&h.LAT.between(-90,90)&h.LON.between(-180,180)&
        h["ELEV(M)"].between(-500,9000)&(h.BEGIN<=20191231)&(h.END>=20190101)].drop_duplicates("id").copy()
    w,e,s,n=REGION
    h=h[~(h.LON.between(w,e)&h.LAT.between(s,n))].copy()
    h["block"]=[block(x,y) for x,y in zip(h.LON,h.LAT)]
    h=h[~h.block.isin(blocks)].copy()
    h["elev_class"]=np.select([h["ELEV(M)"].ge(1500),h["ELEV(M)"].ge(500)],["high1500","mid500"],"low")
    h["zone"]=(np.floor((h.LAT+90)/30).clip(upper=5).astype(int).astype(str)+":"+
        np.floor((h.LON+180)/60).clip(upper=5).astype(int).astype(str))
    h["rank"]=h.id.map(lambda x:hashlib.sha256(("kiri-v045:"+x).encode()).hexdigest())
    # At most one station per 2-degree block within an elevation/zone stratum,
    # then at most six per stratum. Keep sparse strata without substitution.
    chosen=h.sort_values("rank").drop_duplicates(["zone","elev_class","block"]).groupby(["zone","elev_class"]).head(6).copy()
    if len(chosen)<100:raise RuntimeError("insufficient metadata support")
    chosen["source_key"]=chosen.id.map(inv)
    chosen=chosen[["id","LAT","LON","ELEV(M)","block","zone","elev_class","source_key"]].sort_values("id")
    chosen.to_csv(out/"station_plan.csv",index=False)
    p=dict(year=YEAR,excluded_prior_ids=len(forbidden),excluded_fit_blocks=sorted(blocks),schedule=schedule().astype(str).tolist(),
           sites=chosen.to_dict("records"),design="outside regional rectangle; disjoint fit blocks and prior station IDs; 6/zone/elevation class")
    (out/"plan.json").write_text(json.dumps(p,indent=2,allow_nan=False))
    r=dict(status="new_2019_label_blind_plan",planned_sites=len(chosen),zones=int(chosen.zone.nunique()),
      by_elevation=chosen.elev_class.value_counts().to_dict(),slots=len(schedule()),planned_station_slots=len(chosen)*len(schedule()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
def acquire(root,out,shard,nshards=4):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    d=pd.read_csv(pathlib.Path(root)/"station_plan.csv",dtype={"id":str}).rename(columns={"ELEV(M)":"elevation_m"}).iloc[shard::nshards]
    if p["year"]!=YEAR or not pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).equals(schedule()):raise ValueError("plan mismatch")
    gv.YEAR=YEAR;slots=schedule();rows=[];ledger=[]
    def one(r):
        q,m=gv.process((r.source_key,r.zone))
        q=q[q.STATION.eq(r.id)&q.slot.isin(slots)&q.ELEVATION.between(-500,9000)].copy()
        q=q[(abs(q.LONGITUDE-r.LON)<=.03)&(abs(q.LATITUDE-r.LAT)<=.03)&(abs(q.ELEVATION-r.elevation_m)<=100)].copy()
        q["block"]=[block(x,y) for x,y in zip(q.LONGITUDE,q.LATITUDE)]
        q=q[q.block.eq(r.block)&~q.block.isin(p["excluded_fit_blocks"])].copy()
        q["zone"]=r.zone;q["elev_class"]=r.elev_class;q["split"]="test";q["heldout_block"]=True
        q["day"]=q.slot.dt.strftime("%Y-%m-%d")
        m.update(id=r.id,scheduled_rows=len(q),scheduled_fog=int(q.fog.eq(1).sum()))
        return q,m
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(one,r):r for r in d.itertuples(index=False)}
        for f in concurrent.futures.as_completed(tasks):
            r=tasks[f]
            try:q,m=f.result();rows.append(q)
            except Exception as e:m=dict(id=r.id,status="failed",error=repr(e))
            ledger.append(m);print(json.dumps(m),flush=True)
    if not rows:raise RuntimeError("no actual reports")
    q=pd.concat(rows,ignore_index=True)
    if q.duplicated(["STATION","slot"]).any():raise ValueError("duplicate report")
    q.to_csv(out/"scheduled.csv.gz",index=False);q[q.fog.isin([0,1])].to_csv(out/"labelled.csv.gz",index=False)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    r=dict(status="new_2019_station_reports",shard=shard,planned=len(d),downloaded=sum(x["status"]=="ok" for x in ledger),
       records=len(q),labelled=int(q.fog.notna().sum()),fog=int(q.fog.eq(1).sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if r["downloaded"]<.8*len(d):raise RuntimeError("archive support gate")
def merge(planroot,root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    paths=sorted(pathlib.Path(root).rglob("scheduled.csv.gz"))
    if len(paths)!=4:raise ValueError("four observation shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.isin(schedule()).all() or set(d.STATION)-{x["id"] for x in p["sites"]}:raise ValueError("wrong station records")
    if set(d.block)&set(p["excluded_fit_blocks"]):raise ValueError("fit block overlap")
    q=d[d.fog.isin([0,1])].copy()
    d.to_csv(out/"scheduled.csv.gz",index=False);q.to_csv(out/"labelled.csv.gz",index=False)
    report=dict(status="new_2019_label_support",planned_sites=len(p["sites"]),available_stations=int(d.STATION.nunique()),planned_slots=len(schedule()),
        available_slots=int(d.slot.nunique()),available_rows=len(d),labelled=len(q),fog=int(q.fog.sum()),
        elevation={k:dict(n=len(g),fog=int(g.fog.sum()),sites=int(g.STATION.nunique())) for k,g in q.groupby("elev_class")})
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if d.slot.nunique()<.8*len(schedule()) or not len(q):raise RuntimeError("insufficient observed schedule")
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan")
    for k in ("prior","regional","globaltrain","out"):a.add_argument("--"+k,required=True)
    b=sub.add_parser("acquire")
    for k in ("plan","out"):b.add_argument("--"+k,required=True)
    b.add_argument("--shard",type=int,required=True)
    c=sub.add_parser("merge")
    for k in ("plan","root","out"):c.add_argument("--"+k,required=True)
    a=p.parse_args()
    if a.mode=="plan":plan(a.prior,a.regional,a.globaltrain,a.out)
    elif a.mode=="acquire":acquire(a.plan,a.out,a.shard)
    else:merge(a.plan,a.root,a.out)
