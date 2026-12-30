"""Frozen Kyushu observation audit. No map fitting here."""
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import io
import requests
import numpy as np
import pandas as pd
import rasterio
import camera as cm
from realfog import isd

out = Path("audit")
out.mkdir(exist_ok=True)
hours = [9,12,15]
def file(root, pattern):
    p, = Path(root).rglob(pattern)
    return p

maps = {}
for warm, season in enumerate(["nov-apr","may-oct"]):
    a,b = [rasterio.open(file(folder, "*_fog_by_hour_"+season+".tif")) for folder in ["v11","rc12"]]
    assert a.transform == b.transform and a.crs == b.crs and a.shape == b.shape
    maps[warm] = a,b

def sample(lat,lon,warm):
    v = np.array([next(f.sample([(lon,lat)],indexes=[4,5,6])) for f in maps[warm]],float)
    assert np.array_equal(v[0]>10000,v[1]>10000)
    v[v>10000] = np.nan
    return v/100

def score(g,lat,lon,warm):
    a,b = sample(lat,lon,warm)
    i = np.array([hours.index(t.hour) for t in g.t])
    y = g.y.mean()*100
    x,z = a[i].mean(),b[i].mean()
    return dict(n=len(g),days=g.t.dt.date.nunique(),obs=y,v11=x,rc1=z,
                mae11=abs(y-x),maerc=abs(y-z),delta=z-x)

def stations():
    r=requests.get("https://noaa-isd-pds.s3.amazonaws.com/isd-history.csv",timeout=120)
    r.raise_for_status()
    h=pd.read_csv(io.StringIO(r.text),dtype=str)
    h.columns=h.columns.str.strip()
    h["e"],h["la"],h["lo"]=[pd.to_numeric(h[c],errors="coerce") for c in ("ELEV(M)","LAT","LON")]
    h=h[(h.CTRY=="JA") & h.la.between(29,34) & h.lo.between(128.5,132.05)
        & (h.e>=600) & (h.END>="19910101") & (h.BEGIN<="20201231")].copy()
    h["id"]=h.USAF+h.WBAN
    h.to_csv(out/"inventory.csv",index=False)
    tasks=sorted({(y,row.id) for row in h.itertuples() for y in range(1991,2021)})
    print("DATA stations",h.id.tolist(),len(tasks))
    with ThreadPoolExecutor(5) as ex:
        chunks=list(ex.map(isd,tasks))
    pd.DataFrame([(y,s,0 if d is None else d.vis.count()) for (y,s),d in zip(tasks,chunks)],columns=["year","station","valid"]).to_csv(out/"availability.csv",index=False)
    d=pd.concat([x for x in chunks if x is not None]).dropna(subset=["vis"]).copy()
    d["t"]+=pd.Timedelta(hours=9)
    d=d[d.t.dt.hour.isin(hours)].drop_duplicates(["s","t"])
    for col in ["LATITUDE","LONGITUDE","ELEVATION"]:
        d[col]=pd.to_numeric(d[col],errors="coerce")
    d.groupby(["s","LATITUDE","LONGITUDE","ELEVATION"],dropna=False).t.agg(["min","max","size"]).to_csv(out/"locations.csv")
    d=d[d.LATITUDE.between(29,34) & d.LONGITUDE.between(128.5,132.05) & d.ELEVATION.between(600,2000)]
    d["y"]=(d.vis<1000).astype(int)
    d["warm"]=d.t.dt.month.between(5,10)
    d["year"]=d.t.dt.year
    d.groupby(["s","year","warm"]).y.agg(["size","sum"]).to_csv(out/"visibility_years.csv")
    rows=[]
    for (s,w,lat,lon,e),g in d.groupby(["s","warm","LATITUDE","LONGITUDE","ELEVATION"]):
        rows.append(dict(site=s,warm=w,e=e,lat=lat,lon=lon,**score(g,lat,lon,w)))
    pd.DataFrame(rows).to_csv(out/"visibility.csv",index=False)
    print("RESULT visibility",rows)

def cameras():
    sites=pd.read_pickle(file("cs","st.pkl"))
    print("DATA sites",sites.columns.tolist())
    d=pd.read_csv("auto.csv",parse_dates=["time_jst"]).dropna(subset=["in_cloud"])
    d=d[d.time_jst.between("2026-12-21","2026-12-31")].copy()
    d["new"]=d.time_jst.dt.day>=29
    d.groupby(["camera","new","read_as"]).in_cloud.agg(["size","mean"]).to_csv(out/"frames.csv")
    d["t"]=d.time_jst.dt.round("h")
    d["gap"]=(d.time_jst-d.t).abs()
    d=d[(d.gap<=pd.Timedelta(minutes=20)) & d.t.dt.hour.isin(hours) & (d.read_as=="ridge")]
    d=d.sort_values("gap").drop_duplicates(["camera","t"])
    rows=[]
    series={}
    for site,(ids,_) in cm.CAM.items():
        p=sites[sites["name"]==site].iloc[0]
        g=d[d.camera.isin(ids)].groupby("t",as_index=False).in_cloud.mean().rename(columns={"in_cloud":"y"})
        if g.empty: continue
        status="multi" if len(cm.SUM[site])!=1 else "used" if site=="韓国岳" else "screen"
        if status=="screen": series[site]=(p,g)
        for period,q in [("all",g),("new",g[g.t.dt.day>=29])]:
            if len(q):
                rows.append(dict(site=site,status=status,e=p.e,period=period,**score(q,p.lat,p.lon,0)))
    tab=pd.DataFrame(rows)
    tab.to_csv(out/"ridge.csv",index=False)
    print("RESULT ridge",tab.to_string(index=False))
    pairs=[]
    for (m,(p,g)),(n,(q,h)) in combinations(series.items(),2):
        if not ({m,n}<={"新燃岳","高千穂峰"} or (m.startswith("阿蘇") and n.startswith("阿蘇"))): continue
        t=g.merge(h,on="t").t
        if not len(t): continue
        x=score(g[g.t.isin(t)],p.lat,p.lon,0)
        y=score(h[h.t.isin(t)],q.lat,q.lon,0)
        pairs.append(dict(a=m,b=n,dz=abs(p.e-q.e),days=x["days"],same50=p.e//50==q.e//50,
                     **{k:x[k]-y[k] for k in ["obs","v11","rc1"]}))
    pd.DataFrame(pairs,columns=["a","b","dz","days","same50","obs","v11","rc1"]).to_csv(out/"pairs.csv",index=False)
    print("RESULT pairs",pairs)

def park():
    d=pd.read_pickle(file("aso","rows1058.pkl"))
    print("DATA park",d.columns.tolist())
    d["year"]=pd.to_datetime(d.t).dt.year
    d.groupby(["cam","year"]).t.nunique().to_csv(out/"repeat.csv")
    print("RESULT repeat",d.t.nunique())

if __name__=="__main__":
    import sys
    for op in sys.argv[1:]:
        globals()[op]()
