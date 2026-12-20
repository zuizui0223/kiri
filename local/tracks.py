"""Backtrack in time-varying ERA5 10 m winds, sample GLO-90 along each path."""
from pathlib import Path
import pandas as pd
import numpy as np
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
   if r.status_code==404:
     assert globe.is_ocean(y[take],x[take]).all(),name
     tiles[i,j]=None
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


root=Path("inputs")
out=Path("out")
out.mkdir(exist_ok=True)
sites=pd.read_csv("saturation/sites.csv").query("station!='RJCK'")
files=sorted(root.glob("20*.npz"))
assert len(files)==549
def read(prefix):
    fields=[]
    for f in files:
        with np.load(root/(prefix+f.name)) as d:
            fields.append(np.stack([d[k] for k in ["u","v","t","td","ps"]]))
    return np.array(fields,dtype=float)
cur,prev=read(""),read("prev")
with np.load(files[0]) as f:
    lat,lon=f["lat"],f["lon"]
assert np.allclose(np.diff(lat),-.25) and np.allclose(np.diff(lon),.25)
times=np.repeat(np.arange(len(files)),len(sites))
x=np.tile(sites.lon,len(files))
y=np.tile(sites.lat,len(files))
def sample(d,x,y,k):
    u=(x-lon[0])*4
    v=(lat[0]-y)*4
    i,j=v.astype(int),u.astype(int)
    assert min(v.min(),u.min())>=0 and i.max()+1<len(lat) and j.max()+1<len(lon)
    a,b=v-i,u-j
    return ((1-a)*((1-b)*d[times,k,i,j]+b*d[times,k,i,j+1])+
              a*((1-b)*d[times,k,i+1,j]+b*d[times,k,i+1,j+1]))
def velocity(x,y,f):
    u,v=[(1-f)*sample(cur,x,y,k)+f*sample(prev,x,y,k) for k in [0,1]]
    return -u/(111000*np.cos(np.radians(y))),-v/111000
i=np.abs(lat[:,None]-y).argmin(0)
j=np.abs(lon[:,None]-x).argmin(0)
r=pd.DataFrame(dict(station=np.tile(sites.station,len(files)),
    utc=pd.to_datetime([f.stem for f in files],format="%Y%m%d%H",utc=True)[times],
    t=cur[times,2,i,j],td=cur[times,3,i,j],dem=np.tile(sites.dem,len(files)),
    localT=sample(cur,x,y,2),localD=sample(cur,x,y,3)))
X=[x];Y=[y]
for k in range(120):
    dx,dy=velocity(x,y,k/120)
    dx,dy=velocity(x+15*dx,y+15*dy,(k+.5)/120)
    x=x+30*dx
    y=y+30*dy
    X.append(x);Y.append(y)
r["sourceT"],r["sourceD"],r["sourceP"]=[sample(prev,x,y,k) for k in [2,3,4]]
r["sourceX"],r["sourceY"]=x,y
# Subdivide 30 s trajectory segments to <=90 m spacing, with a common temporal grid.
xx,yy=np.stack(X),np.stack(Y)
seg=111000*np.hypot(np.diff(xx,axis=0)*np.cos(np.radians(yy[:-1])),np.diff(yy,axis=0))
r["distance"]=seg.sum(0)
n=int(np.ceil(seg.max()/90))
print("substeps",n,"km",r.distance.describe()/1000)
parts=[]
for k in range(n):
    a=xx[:-1]+np.diff(xx,axis=0)*k/n
    b=yy[:-1]+np.diff(yy,axis=0)*k/n
    z=terrain(a.ravel(),b.ravel()).reshape(a.shape)
    z[globe.is_ocean(b,a)]=0
    parts.append(z.astype("float32"))
z=np.vstack([np.stack(parts,axis=1).reshape(-1,len(r)),terrain(x,y)])
z[-1,globe.is_ocean(y,x)]=0
assert np.allclose(terrain(xx[0],yy[0]),r.dem,atol=.1)
z[0]=r.dem
assert np.isfinite(z).all() and z.min()>-150
np.savez_compressed(out/"height.npz",z=z[::-1])
r.to_csv(out/"paths.csv",index=False)
print("paths",z.shape)
