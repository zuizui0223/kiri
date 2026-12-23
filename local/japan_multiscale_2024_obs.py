from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,time
import numpy as np,pandas as pd,requests
out=Path("out");out.mkdir(exist_ok=True)
cat=pd.read_csv("stations/new_sites.csv");cat["id"]=cat.station.str[1:]
assert len(cat)==147
def get(url):
    for i in range(3):
        try:
            r=requests.get(url,timeout=60)
            if r.status_code==404:return None
            r.raise_for_status();return r.content
        except requests.RequestException:
            if i==2:raise
            time.sleep(1)
def code(v,lo,hi):
    x=v.fillna("").astype(str).str.split(",")
    n=pd.to_numeric(x.str[0],errors="coerce")
    return n.between(lo,hi)&x.str[1].isin(["0","1","4","5","9"])
def read(r):
    try:
        b=get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/2024/{r.id}.csv")
        if b is not None and b[:200].lstrip().startswith(b"<"):raise ValueError("non-CSV response: "+repr(b[:120]))
        if b is None:return r.id,"404",0,None
        x=pd.read_csv(io.BytesIO(b),dtype=str,low_memory=False)
        if not {"VIS","DATE"}.issubset(x):return r.id,"missing fields",0,None
        t=pd.to_datetime(x.DATE,format="mixed")
        x["utc"]=t.dt.round("h");x["offset"]=(t-x.utc).abs().dt.total_seconds()
        vis=x.VIS.fillna("").astype(str).str.split(",")
        x["vis"]=pd.to_numeric(vis.str[0],errors="coerce")
        x=x[x.utc.dt.hour.isin([0,6])&(x.offset<=1800)&x.vis.between(0,999998)&vis.str[1].isin(["0","1","4","5","9"])].copy()
        if not len(x):return r.id,"no valid visibility",0,None
        x=x.sort_values("offset").drop_duplicates("utc");x=x[x.utc.dt.year==2024].copy()
        if len(x)<300 or x.utc.dt.hour.value_counts().reindex([0,6],fill_value=0).min()<100:return r.id,"insufficient coverage",len(x),None
        fog=np.zeros(len(x),bool);known=np.zeros(len(x),bool)
        for c in x:
            if c.startswith("MW") and c[2:].isdigit():
                fog|=code(x[c],41,49).fillna(False).to_numpy(dtype=bool);known|=code(x[c],0,98).fillna(False).to_numpy(dtype=bool)
            if c.startswith("AW") and c[2:].isdigit():
                fog|=code(x[c],30,35).fillna(False).to_numpy(dtype=bool);known|=code(x[c],0,98).fillna(False).to_numpy(dtype=bool)
        x["fog"]=np.where((x.vis<1000)&~known,np.nan,((x.vis<1000)&fog).astype(float))
        x["lowvis"]=(x.vis<1000).astype(int)
        x["station"]="n"+r.id
        x["actual_time"]=x.DATE
        return r.id,"eligible",len(x),x[["station","utc","actual_time","vis","fog","lowvis"]]
    except Exception as e:
        return r.id,"error:"+str(e)[:180],0,None
with ThreadPoolExecutor(12) as pool: results=list(pool.map(read,cat.itertuples()))
audit=pd.DataFrame([(i,status,n) for i,status,n,_ in results],columns=["id","status","n"]);audit.to_csv(out/"acquisition.csv",index=False)
assert not audit.status.str.startswith("error:").any(),audit[audit.status.str.startswith("error:")].to_string()
obs=pd.concat([x for _,_,_,x in results if x is not None],ignore_index=True)
obs.to_csv(out/"obs2024.csv.gz",index=False)
print("sites",obs.station.nunique(),"obs",len(obs),"fog",obs.fog.sum(),"unknown",obs.fog.isna().sum(),flush=True)
