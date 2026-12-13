"""V0.13: independent 2023 ISD observation panel; no selection on weather.
Exclude all station IDs in the 2024 observation inventory and its actual rows.
Sampling uses station-history geography/elevation; preserve the frozen 2023 dates.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib,re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
YEAR=2023
SLOTS=pd.DatetimeIndex([d+pd.Timedelta(hours=h) for d in pd.date_range("2023-01-01","2023-12-31",freq="7D",tz="UTC") for h in (0,6,12,18)])
def inventory(s):
    token=None;keys=[]
    for _ in range(100):
        p={"list-type":"2","prefix":f"{YEAR}/","max-keys":"1000"}
        if token:p["continuation-token"]=token
        root=ET.fromstring(gv.get(s,gv.BASE,params=p).content)
        keys.extend(x.text for x in root.findall(".//{*}Key") if re.fullmatch(r"2023/\d{11}\.csv",x.text or ""))
        token=root.findtext(".//{*}NextContinuationToken")
        if not token:break
    else:raise RuntimeError("inventory truncated")
    if not keys:raise RuntimeError("empty inventory")
    return {k.split("/")[-1].split(".")[0]:k for k in sorted(set(keys))}
def count(q):
    return dict(rows=int(len(q)),labelled=int(q.fog.notna().sum()),fog=int((q.fog==1).sum()),
        positive_sites=int(q.loc[q.fog==1,"STATION"].nunique()),sites=int(q.STATION.nunique()))
def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    prior=pathlib.Path(prior)
    plans=list(prior.rglob("plan.json"));archives=list(prior.rglob("visibility_hourly.csv.gz"))
    if len(plans)!=1 or len(archives)!=1:raise ValueError("missing exact 2024 observation archive")
    plan=json.loads(plans[0].read_text())
    forbidden={str(v[0]).split("/")[-1].split(".")[0] for v in plan["selected"]}
    forbidden.update(pd.read_csv(archives[0],usecols=["STATION"],dtype=str).STATION.dropna().unique())
    s=gv.session();keys=inventory(s)
    h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    required={"USAF","WBAN","LAT","LON","BEGIN","END","ELEV(M)"}
    if not required<=set(h):raise ValueError("missing station history fields")
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ["LAT","LON","BEGIN","END","ELEV(M)"]:h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.id.isin(keys)&~h.id.isin(forbidden)&h.LAT.between(-90,90)&h.LON.between(-180,180)&h["ELEV(M)"].between(-500,9000)&(h.BEGIN<=20231231)&(h.END>=20230101)].drop_duplicates("id").copy()
    h["stratum"]=(np.floor((h.LAT+90)/30).clip(upper=5).astype(int).astype(str)+":"+
      np.floor((h.LON+180)/60).clip(upper=5).astype(int).astype(str)+":"+
      np.where(h["ELEV(M)"]>=500,"high","low"))
    h["rank"]=h.id.map(lambda x:hashlib.sha256(("kiri-external-v013:"+x).encode()).hexdigest())
    selected=h.sort_values("rank").groupby("stratum").head(3)
    jobs=[(keys[r.id],r.stratum) for r in selected.itertuples()]
    plan=dict(status="frozen_before_label_retrieval",year=YEAR,design="three stations per 30x60 degree geographic bin and elevation class (>=500m)",
        inventory=len(keys),excluded_2024_ids=len(forbidden),selected=jobs,slots=[str(t) for t in SLOTS])
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    if not jobs:raise ValueError("empty independent panel")
    gv.YEAR=YEAR
    frames=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(gv.process,j):j for j in jobs}
        for fut in concurrent.futures.as_completed(tasks):
            key,g=tasks[fut]
            try:
                d,m=fut.result();d=d[d.slot.isin(SLOTS)&~d.STATION.isin(forbidden)].copy()
                frames.append(d);m.update(scheduled_subset=count(d))
            except Exception as e:m=dict(key=key,stratum=g,status="failed",error=repr(e))
            ledger.append(m);print(json.dumps(m),flush=True)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not frames:raise RuntimeError("no actual 2023 observations")
    d=pd.concat(frames,ignore_index=True)
    conflicts=d.groupby(["STATION","slot"]).fog.transform("nunique")>1
    d=d[~conflicts].sort_values("offset_minutes").drop_duplicates(["STATION","slot"])
    d["day"]=d.slot.dt.strftime("%Y-%m-%d");d["split"]="external_2023"
    d.to_csv(out/"scheduled_observations.csv.gz",index=False)
    q=d[d.fog.isin([0,1])].copy()
    q.to_csv(out/"labelled_external.csv.gz",index=False)
    report=dict(status="independent_station_year_observation_support",selected=len(jobs),downloaded=sum(x["status"]=="ok" for x in ledger),
        scheduled_slots=len(SLOTS),**count(d),positive_days=int(q.loc[q.fog==1,"day"].nunique()),
        high_elevation=count(d[d.ELEVATION>=500]),overlap_with_2024_ids=int(d.STATION.isin(forbidden).sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if report["downloaded"]<.8*len(jobs) or not len(q):raise RuntimeError("insufficient acquisition")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.prior,a.out)
