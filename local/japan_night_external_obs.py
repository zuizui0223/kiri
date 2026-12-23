from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,time
import numpy as np,pandas as pd,requests
out=Path("out");out.mkdir(exist_ok=True)
old=pd.read_csv("frozen/sites.csv")
url="https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
def get(url):
    for i in range(3):
        try:
            r=requests.get(url,timeout=60)
            if r.status_code==404:return None
            r.raise_for_status();return r.content
        except requests.RequestException:
            if i==2:raise
            time.sleep(1)
cat=pd.read_csv(io.BytesIO(get(url)),dtype={"USAF":str,"WBAN":str,"BEGIN":str,"END":str})
cat=cat[(cat.CTRY=="JA")&(cat.BEGIN<="20230101")&(cat.END>="20231231")&cat.LAT.between(24,46)&cat.LON.between(122,147)].copy()
cat["id"]=cat.USAF+cat.WBAN
# A geographic guard excludes alternate IDs for the same physical location.
lat=cat.LAT.to_numpy()[:,None];lon=cat.LON.to_numpy()[:,None]
distance=np.hypot((lat-old.LATITUDE.to_numpy())*111.2,(lon-old.LONGITUDE.to_numpy())*111.2*np.cos(np.radians(lat)))
cat["nearest_old_km"]=distance.min(1)
cat=cat[(cat.nearest_old_km>=20)&~cat.USAF.str[:5].isin(old.station.astype(str))].sort_values("id").drop_duplicates("id")
cat.to_csv(out/"candidate_catalog.csv",index=False)
print("available candidates",len(cat),flush=True)
def code(v,lo,hi):
    x=v.fillna("").astype(str).str.split(",")
    n=pd.to_numeric(x.str[0],errors="coerce")
    return n.between(lo,hi)&x.str[1].isin(["0","1","4","5","9"])
def read(r):
    try:
        b=get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/2023/{r.id}.csv")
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
        x=x.sort_values("offset").drop_duplicates("utc")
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
good=cat.merge(audit[audit.status=="eligible"],on="id")
# Deduplicate new stations <5 km apart using best coverage, never label outcome.
chosen=[]
for r in good.sort_values(["n","id"],ascending=[False,True]).itertuples():
    if all(np.hypot((r.LAT-q.LAT)*111.2,(r.LON-q.LON)*111.2*np.cos(np.radians(r.LAT)))>=5 for q in chosen):chosen.append(r)
keep=pd.DataFrame([r._asdict() for r in chosen])
assert len(keep)>=8,good
obs=pd.concat([x for i,_,_,x in results if i in set(keep.id)],ignore_index=True)
new=pd.DataFrame({"station":"n"+keep.id,"LATITUDE":keep.LAT,"LONGITUDE":keep.LON,"nearest_old_km":keep.nearest_old_km})
# Namedtuple sanitizes invalid CSV header names; use catalog original fields instead.
new=new.merge(cat[["id","STATION NAME","ELEV(M)"]].assign(station=lambda s:"n"+s.id).drop(columns="id"),on="station").rename(columns={"STATION NAME":"NAME","ELEV(M)":"ELEVATION"})
new["region"]=np.select([new.LATITUDE>=41.3,new.LATITUDE>=37,new.LONGITUDE>=135],["north","northeast","central"],default="southwest")
new.to_csv(out/"new_sites.csv",index=False);obs.to_csv(out/"new_obs.csv.gz",index=False)
old["station"]="o"+old.station.astype(str)
old[["station","LATITUDE","LONGITUDE","ELEVATION"]].to_csv(out/"old_sites.csv",index=False)
print("new sites",len(new),"observations",len(obs),"fog",obs.fog.sum(),"missing lowvis type",obs.fog.isna().sum(),flush=True)
