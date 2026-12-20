"""Frozen regional station sampling for satellite increment test. No weather-selected stations."""
import argparse, concurrent.futures, hashlib, io, json, pathlib, re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scripts import global_visibility as gv

REGION=(-105.,-65.,25.,49.)
def block(lon,lat):
    return f"{int(np.floor(lon/2))}:{int(np.floor(lat/2))}"
def heldout(b):
    return int(hashlib.sha256(("kiri-satellite-v026-block:"+b).encode()).hexdigest()[:8],16)%4==0
def rank(station):
    return hashlib.sha256(("kiri-satellite-v026-site:"+station).encode()).hexdigest()
def schedule(year):
    return pd.DataFrame([dict(slot=pd.Timestamp(year=year,month=m,day=d,hour=h,tz="UTC"),
         split="test" if year==2022 else ("cal" if (2*(m-1)+i)%3==2 else "train"))
         for m in range(1,13) for i,d in enumerate((1,15)) for h in (0,6,12,18)])
def inventory(s,year):
    ids={};token=None
    for _ in range(100):
        p={"list-type":"2","prefix":f"{year}/","max-keys":"1000"}
        if token:p["continuation-token"]=token
        root=ET.fromstring(gv.get(s,gv.BASE,params=p).content)
        for el in root.findall(".//{*}Key"):
            k=el.text or ""
            if re.fullmatch(rf"{year}/\d{{11}}\.csv",k):ids[k.split("/")[-1][:-4]]=k
        token=root.findtext(".//{*}NextContinuationToken")
        if not token:break
    else:raise RuntimeError("inventory pagination incomplete")
    if not ids:raise RuntimeError("empty station archive")
    return ids
def run(year,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=gv.session();ids=inventory(s,year)
    h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    w,e,ss,n=REGION
    h=h[h.id.isin(ids)&h.LON.between(w,e)&h.LAT.between(ss,n)&h["ELEV(M)"].between(-100,5000)&
         (h.BEGIN<=year*10000+1231)&(h.END>=year*10000+101)].drop_duplicates("id").copy()
    h["block"]=[block(x,y) for x,y in zip(h.LON,h.LAT)]
    h["heldout_block"]=h.block.map(heldout)
    h=h[h.heldout_block.eq(year==2022)].copy()
    h["elev_class"]=np.where(h["ELEV(M)"]>=500,"high","low")
    h["rank"]=h.id.map(rank)
    h=h.sort_values("rank").groupby(["block","elev_class"]).head(3)
    plan=schedule(year)
    (out/"plan.json").write_text(json.dumps(dict(year=year,region=REGION,sites=h[["id","block","elev_class","LON","LAT","ELEV(M)"]].to_dict("records"),
        schedule=plan.assign(slot=plan.slot.astype(str)).to_dict("records"),scope="frozen independent of weather values"),indent=2))
    if len(h)<20:raise RuntimeError("insufficient metadata-selected sites")
    gv.YEAR=year;rows=[];ledger=[]
    jobs=[(ids[r.id],r.block,r.id) for r in h.itertuples()]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futures={ex.submit(gv.process,(key,b)):(key,b,station) for key,b,station in jobs}
        for f in concurrent.futures.as_completed(futures):
            key,b,station=futures[f]
            try:
                d,m=f.result()
                d=d[d.STATION.astype(str).eq(station)&d.LONGITUDE.between(w,e)&d.LATITUDE.between(ss,n)].copy()
                d=d[[block(x,y)==b for x,y in zip(d.LONGITUDE,d.LATITUDE)]].copy() if len(d) else d
                d=d.merge(plan,on="slot",how="inner",validate="many_to_one")
                d["block"]=b;d["heldout_block"]=year==2022
                rows.append(d);m["scheduled_rows"]=len(d)
            except Exception as exc:m=dict(key=key,status="failed",error=repr(exc))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no station reports")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station/time")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d.to_csv(out/"scheduled.csv.gz",index=False)
    q=d[d.fog.isin([0,1])].copy()
    q.to_csv(out/"labelled.csv.gz",index=False)
    report=dict(year=year,planned_sites=len(jobs),downloaded=sum(x["status"]=="ok" for x in ledger),
                labelled=len(q),fog=int(q.fog.sum()),positive_sites=int(q.loc[q.fog.eq(1),"STATION"].nunique()),
                positive_days=int(q.loc[q.fog.eq(1),"day"].nunique()),scheduled_times=len(plan),
                actual_labelled_times=int(q.slot.nunique()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["downloaded"]<.8*len(jobs) or q.slot.nunique()<.8*len(plan):raise RuntimeError("insufficient station acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--year",type=int,choices=[2022,2024],required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.year,a.out)
