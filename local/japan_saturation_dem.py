from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io,time
import numpy as np,pandas as pd,requests,rasterio
from rasterio.io import MemoryFile
out=Path("out");out.mkdir(exist_ok=True)
s=pd.concat([pd.read_csv("stations/old_sites.csv"),pd.read_csv("stations/new_sites.csv")],ignore_index=True)
def name(i,j):
    return f"Copernicus_DSM_COG_30_{'N' if i>=0 else 'S'}{abs(i):02d}_00_{'E' if j>=0 else 'W'}{abs(j):03d}_00_DEM"
def fetch(ij):
    i,j=ij;n=name(i,j);url=f"https://copernicus-dem-90m.s3.amazonaws.com/{n}/{n}.tif"
    for k in range(3):
        try:
            r=requests.get(url,timeout=90)
            if r.status_code==404:return i,j,None
            r.raise_for_status()
            with MemoryFile(r.content) as f:
                with f.open() as a:
                    arr=a.read(1);inv=~a.transform
                    if a.nodata is not None:arr=np.where(arr==a.nodata,np.nan,arr)
            return i,j,(arr,inv)
        except Exception:
            if k==2:raise
            time.sleep(1)
def positions(r):
    xy=np.arange(-1980,1981,90);X,Y=np.meshgrid(xy,xy);mask=(X**2+Y**2<=1980**2)
    x=r.LONGITUDE+X[mask]/(111320*np.cos(np.radians(r.LATITUDE)));y=r.LATITUDE+Y[mask]/111320
    # Equal-sized sample lattice for approximate coarse cell mean, station-independent.
    a=np.linspace(-.123,.123,49);A,B=np.meshgrid(a,a)
    gx=np.round(r.LONGITUDE*4)/4+A.ravel();gy=np.round(r.LATITUDE*4)/4+B.ravel()
    return x,y,gx,gy,mask
keys=set()
for r in s.itertuples():
    x,y,gx,gy,_=positions(r)
    keys.update(zip(np.floor(np.r_[y,gy,r.LATITUDE]).astype(int),np.floor(np.r_[x,gx,r.LONGITUDE]).astype(int)))
print("tiles",len(keys),flush=True)
tiles={}
with ThreadPoolExecutor(8) as pool:
    for i,j,a in pool.map(fetch,sorted(keys)):tiles[i,j]=a
pd.DataFrame([(i,j,a is not None) for (i,j),a in tiles.items()],columns=["lat","lon","present"]).to_csv(out/"tiles.csv",index=False)
def sample(x,y):
    x=np.asarray(x);y=np.asarray(y);z=np.full(x.shape,np.nan)
    for i,j in set(zip(np.floor(y).astype(int),np.floor(x).astype(int))):
        a=tiles[i,j]
        if a is None:continue
        v,inv=a;mask=(np.floor(y)==i)&(np.floor(x)==j)
        c,r=inv*(x[mask],y[mask]);c=np.clip(np.floor(c).astype(int),0,v.shape[1]-1);r=np.clip(np.floor(r).astype(int),0,v.shape[0]-1)
        z[mask]=v[r,c]
    return z
rows=[]
for r in s.itertuples():
    x,y,gx,gy,mask=positions(r)
    h=sample(x,y);g=sample(gx,gy);center=sample([r.LONGITUDE],[r.LATITUDE])[0]
    assert np.isfinite(center) and np.isfinite(h).mean()>=.75 and np.isfinite(g).mean()>=.5,(r.station,center,np.isfinite(h).mean(),np.isfinite(g).mean())
    med=np.nanmedian(h);p25,p75=np.nanquantile(h,[.25,.75])
    rows.append([r.station,center,med,p25,p75,center-med,np.nanmean(g),center-np.nanmean(g),np.isfinite(h).mean(),np.isfinite(g).mean(),r.ELEVATION,center-r.ELEVATION])
df=pd.DataFrame(rows,columns="station dem90 median2km p25 p75 tpi coarse_dem delta_z local_coverage coarse_coverage metadata_elev dem_metadata_delta".split())
df.to_csv(out/"terrain.csv",index=False);print(df.describe().to_string(),flush=True)
