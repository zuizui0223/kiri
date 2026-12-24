from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io,time
import numpy as np,pandas as pd,requests
out=Path("out");out.mkdir(exist_ok=True)
old=pd.concat([pd.read_csv("japan/old_sites.csv"),pd.read_csv("japan/new_sites.csv")],ignore_index=True)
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
cat=cat[(cat.CTRY=="CH")&(cat.BEGIN<="20210101")&(cat.END>="20241231")&cat.LAT.between(27,36)&cat.LON.between(114,122)].copy()
cat["id"]=cat.USAF+cat.WBAN
lat=cat.LAT.to_numpy()[:,None];lon=cat.LON.to_numpy()[:,None]
distance=np.hypot((lat-old.LATITUDE.to_numpy())*111.2,(lon-old.LONGITUDE.to_numpy())*111.2*np.cos(np.radians(lat)))
cat["nearest_old_km"]=distance.min(1)
cat=cat[(cat.nearest_old_km>=20)&~("n"+cat.id).isin(old.station)].sort_values("id").drop_duplicates("id")
cat.to_csv(out/"candidate_catalog.csv",index=False)
assert len(cat)>0
print("China available candidates",len(cat),flush=True)
def code(v,lo,hi):
    x=v.fillna("").astype(str).str.split(",")
    n=pd.to_numeric(x.str[0],errors="coerce")
    return n.between(lo,hi)&x.str[1].isin(["0","1","4","5","9"])
def read(job):
    r,yr=job
    try:
        b=get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/{yr}/{r.id}.csv")
        if b is not None and b[:200].lstrip().startswith(b"<"):raise ValueError("non-CSV response: "+repr(b[:120]))
        if b is None:return r.id,yr,"404",0,None
        x=pd.read_csv(io.BytesIO(b),dtype=str,low_memory=False)
        if not {"VIS","DATE"}.issubset(x):return r.id,yr,"missing fields",0,None
        t=pd.to_datetime(x.DATE,format="mixed")
        x["utc"]=t.dt.round("h");x["offset"]=(t-x.utc).abs().dt.total_seconds()
        vis=x.VIS.fillna("").astype(str).str.split(",")
        x["vis"]=pd.to_numeric(vis.str[0],errors="coerce")
        x=x[x.utc.dt.hour.isin([0,6])&(x.offset<=1800)&x.vis.between(0,999998)&vis.str[1].isin(["0","1","4","5","9"])].copy()
        if not len(x):return r.id,yr,"no valid visibility",0,None
        x=x.sort_values("offset").drop_duplicates("utc");x=x[x.utc.dt.year==yr].copy()
        if len(x)<300 or x.utc.dt.hour.value_counts().reindex([0,6],fill_value=0).min()<100:return r.id,yr,"insufficient coverage",len(x),None
        fog=np.zeros(len(x),bool);known=np.zeros(len(x),bool)
        for c in x:
            if c.startswith("MW") and c[2:].isdigit():
                fog|=code(x[c],41,49).fillna(False).to_numpy(dtype=bool);known|=code(x[c],0,98).fillna(False).to_numpy(dtype=bool)
            if c.startswith("AW") and c[2:].isdigit():
                fog|=code(x[c],30,35).fillna(False).to_numpy(dtype=bool);known|=code(x[c],0,98).fillna(False).to_numpy(dtype=bool)
        x["fog"]=np.where((x.vis<1000)&~known,np.nan,((x.vis<1000)&fog).astype(float))
        x["lowvis"]=(x.vis<1000).astype(int)
        x["station"]="ch"+r.id
        x["actual_time"]=x.DATE
        return r.id,yr,"eligible",len(x),x[["station","utc","actual_time","vis","fog","lowvis"]]
    except Exception as e:
        return r.id,yr,"error:"+str(e)[:180],0,None
years=[2021,2024]
with ThreadPoolExecutor(12) as pool: results=list(pool.map(read,[(r,yr) for r in cat.itertuples() for yr in years]))
audit=pd.DataFrame([(i,yr,status,n) for i,yr,status,n,_ in results],columns=["id","year","status","n"]);audit.to_csv(out/"acquisition.csv",index=False)
assert not audit.status.str.startswith("error:").any(),audit[audit.status.str.startswith("error:")].to_string()
good=audit[audit.status=="eligible"].groupby("id").agg(years=("year","nunique"),n=("n","sum")).reset_index()
good=cat.merge(good[good.years==2],on="id")
chosen=[]
for r in good.sort_values(["n","id"],ascending=[False,True]).itertuples():
    if sum((q.LAT>=31.5,q.LON>=118)==(r.LAT>=31.5,r.LON>=118) for q in chosen)>=18:continue
    if all(np.hypot((r.LAT-q.LAT)*111.2,(r.LON-q.LON)*111.2*np.cos(np.radians(r.LAT)))>=5 for q in chosen):chosen.append(r)
keep=pd.DataFrame([r._asdict() for r in chosen])
assert len(keep)>=8,good
obs=pd.concat([x for i,yr,_,_,x in results if i in set(keep.id)],ignore_index=True)
new=pd.DataFrame({"station":"ch"+keep.id,"LATITUDE":keep.LAT,"LONGITUDE":keep.LON,"nearest_old_km":keep.nearest_old_km})
new=new.merge(cat[["id","STATION NAME","ELEV(M)"]].assign(station=lambda s:"ch"+s.id).drop(columns="id"),on="station").rename(columns={"STATION NAME":"NAME","ELEV(M)":"ELEVATION"})
# Four independent geographical quadrants fixed by coordinates, not assigned Japanese coefficients.
new["region"]=np.char.add(np.where(new.LATITUDE>=31.5,"north_","south_"),np.where(new.LONGITUDE>=118,"east","west"))
new.to_csv(out/"new_sites.csv",index=False);obs.to_csv(out/"new_obs.csv.gz",index=False)
print("new sites",len(new),"observations",len(obs),"fog",obs.fog.sum(),"missing lowvis type",obs.fog.isna().sum(),flush=True)