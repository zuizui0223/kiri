import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
from japan_weather_pilot import IEM,get,label
from io import StringIO
sites=pd.read_csv("saturation/sites.csv")
def one(year):
    res=get(IEM,params=dict(network="JP_ASOS",station=list(sites.station),data=["vsby","metar","tmpf","dwpf"],
        year1=year,month1=6,day1=1,year2=year,month2=8,day2=1,tz="Etc/UTC",
        format="onlycomma",latlon="yes",missing="M",report_type=3))
    a=pd.read_csv(StringIO(res.text),comment="#",na_values=["M"])
    a["valid"]=pd.to_datetime(a.valid,utc=True)
    a["fog"]=[label(v,m) for v,m in zip(pd.to_numeric(a.vsby,errors="coerce"),a.metar)]
    a=a[a.station.isin(sites.station)].copy()
    a["utc"]=a.valid.dt.round("h")
    a["delta"]=(a.utc-a.valid).abs().dt.total_seconds()
    a=a[a.utc.dt.hour.isin([0,6,18]) & a.delta.le(600)]
    return a
import time
rows=[]
for year in (2023,2024,2025):
    rows.append(one(year))
    time.sleep(8)
x=pd.concat(rows)
assert x.station.nunique()==10
x=x.sort_values("delta").drop_duplicates(["station","utc"]).merge(sites,on="station",suffixes=("","_ref"))
assert (x.lat-x.lat_ref).abs().max()<0.001 and (x.lon-x.lon_ref).abs().max()<0.001
x=x[x.utc.dt.month.isin([6,7])]
Path("out").mkdir(exist_ok=True)
print(x.groupby([x.utc.dt.year,"station"]).fog.agg(["size","count","sum"]))
x[["station","utc","fog","delta","vsby","tmpf","dwpf"]].to_csv("out/labels.csv",index=False)

import rasterio as rio
from global_land_mask import globe
tiles={}

def terrain(x,y,ix=None,iy=None):
 if ix is None:ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
 z=np.zeros(x.shape)
 for i,j in set(zip(ix,iy)):
  take=(ix==i)&(iy==j)
  if (i,j) not in tiles:
   name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
   import requests
   url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
   for k in range(4):
    r=requests.get(url,timeout=45)
    if r.ok or r.status_code==404:break
   if r.status_code==404:tiles[i,j]=None
   else:
    r.raise_for_status()
    with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
  if tiles[i,j] is not None:
   a,tr=tiles[i,j]
   rr,cc=map(np.asarray,rio.transform.rowcol(tr,x[take],y[take]))
   di=(cc>=a.shape[1]).astype(int)-(cc<0).astype(int)
   dj=(rr<0).astype(int)-(rr>=a.shape[0]).astype(int)
   outside=(di!=0)|(dj!=0)
   values=np.zeros(len(rr))
   values[~outside]=a[rr[~outside],cc[~outside]]
   if outside.any():
    values[outside]=terrain(x[take][outside],y[take][outside],i+di[outside],j+dj[outside])
   z[take]=values
 return z

theta=np.arange(72)*np.pi/36
radius=np.r_[np.arange(.1,5.01,.1),np.arange(6,81)]
for r in sites.itertuples():
    dx=1/(111*np.cos(np.radians(r.lat)))
    X=r.lon+np.outer(np.sin(theta),radius)*dx
    Y=r.lat+np.outer(np.cos(theta),radius)/111
    sea=globe.is_ocean(Y,X)
    z=terrain(X[:,:55].flatten(),Y[:,:55].flatten()).reshape(72,55)
    assert np.isfinite(z).all() and z.min()>-200
    z[sea[:,:55]]=0
    assert abs(terrain(np.array([r.lon]),np.array([r.lat]))[0]-r.dem)<.1
    print(r.station,r.dem,np.median(z[:,29])-r.dem)
    np.savez_compressed("out/"+r.station,x=X,y=Y,sea=sea,z=z,radius=radius)
