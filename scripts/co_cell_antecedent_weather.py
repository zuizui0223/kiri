"""Refetch actual 2021 TMP/DEW/WND for exact pinned routine reports.
Only endpoints of geometrically aligned pairs, independent of fog labels.
"""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from scripts.global_visibility import BASE,session,get,ROUTINE
from scripts.terrain_thermo_reference import temp
from kiri.antecedent_thermo import wind_speed
YEAR=2021
def one(key,q):
    if not key.startswith("2021/"):raise ValueError("wrong source year")
    with session() as s:r=get(s,BASE+"/"+key)
    a=pd.read_csv(io.BytesIO(r.content),dtype=str,low_memory=False)
    req={"STATION","DATE","REPORT_TYPE","TMP","DEW","WND"}
    if not req<=set(a):raise ValueError("missing weather fields")
    a=a[a.REPORT_TYPE.isin(ROUTINE)].copy()
    a["time"]=pd.to_datetime(a.DATE,utc=True,errors="coerce")
    a=a[a.time.isin(q.time)].copy()
    a["t_K"]=a.TMP.map(temp);a["td_K"]=a.DEW.map(temp);a["wind_ms"]=a.WND.map(wind_speed)
    keys=["STATION","time","REPORT_TYPE"];fields=["t_K","td_K","wind_ms"]
    a=a[keys+fields].drop_duplicates()
    conflict=a.groupby(keys)[fields].transform("nunique").gt(1).any(axis=1)
    a=a[~conflict].copy()
    # Combine complementary missing fields only within the exact same report key.
    a=a.groupby(keys,as_index=False)[fields].first()
    out=q.merge(a,on=keys,how="left",validate="many_to_one")
    impossible=out.td_K>out.t_K+.5
    out.loc[impossible,["t_K","td_K"]]=np.nan
    out["depression_K"]=out.t_K-out.td_K
    return out,dict(status="ok",key=key,rows=len(out),temperature=int(out.t_K.notna().sum()),
      dewpoint=int(out.td_K.notna().sum()),wind=int(out.wind_ms.notna().sum()),conflicting_source_rows=int(conflict.sum()))
def run(pairroot,obs,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    pairs=pd.read_csv(pathlib.Path(pairroot)/"aligned_station_pairs.csv.gz",usecols=["pair_id"])
    if len(pairs)!=375373:raise ValueError("wrong pinned pair panel")
    eligible=set(pairs.pair_id.str.split(":").explode())
    d=pd.read_csv(obs,dtype={"STATION":str})
    d=d[d.STATION.isin(eligible)].copy()
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any() or not d.slot.dt.year.eq(YEAR).all():raise ValueError("wrong observation keys")
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(one,k,q):k for k,q in d.groupby("source_key")}
        for f in concurrent.futures.as_completed(tasks):
            try:q,r=f.result();rows.append(q)
            except Exception as e:r=dict(status="failed",key=tasks[f],error=repr(e))
            ledger.append(r);print(json.dumps(r),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    if not rows:raise RuntimeError("no actual weather observations")
    q=pd.concat(rows,ignore_index=True)
    q[["STATION","slot","time","REPORT_TYPE","t_K","td_K","wind_ms","depression_K"]].to_csv(out/"weather.csv.gz",index=False)
    report=dict(status="matched_original_hourly_weather",planned_stations=len(tasks),successful_stations=sum(r["status"]=="ok" for r in ledger),
        rows=len(q),temperature=int(q.t_K.notna().sum()),dewpoint=int(q.td_K.notna().sum()),wind=int(q.wind_ms.notna().sum()))
    (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if report["successful_stations"]<.8*len(tasks):raise RuntimeError("weather acquisition gate")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pairs","observations","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.pairs,a.observations,a.out)
