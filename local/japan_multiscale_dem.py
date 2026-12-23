from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import io,time
import numpy as np,pandas as pd,requests,rasterio
from rasterio.io import MemoryFile
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("stations/new_sites.csv")
assert len(s)==147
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
def positions(r,radius,step):
    xy=np.arange(-radius,radius+1,step);X,Y=np.meshgrid(xy,xy);dist=np.hypot(X,Y);mask=dist<=radius
    x=r.LONGITUDE+X[mask]/(111320*np.cos(np.radians(r.LATITUDE)));y=r.LATITUDE+Y[mask]/111320
    angle=np.mod(np.degrees(np.arctan2(X[mask],Y[mask])),360)
    return x,y,dist[mask],angle
keys=set()
for r in s.itertuples():
    for rad,step in [(1980,90),(15120,270)]:
        x,y,_,_=positions(r,rad,step)
        keys.update(zip(np.floor(y).astype(int),np.floor(x).astype(int)))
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
    x,y,_,_=positions(r,1980,90);h=sample(x,y)
    center=sample([r.LONGITUDE],[r.LATITUDE])[0]
    assert np.isfinite(center) and np.isfinite(h).mean()>=.75
    floor=np.nanquantile(h,.10);med=np.nanmedian(h);height=max(0,center-floor)
    x,y,dist,ang=positions(r,15120,270);b=sample(x,y)
    row=[r.station,center,med,center-med,floor,height,np.exp(-height/75)]
    for rad in [5000,15000]:
        ok=(dist>1980)&(dist<=rad)
        cov=np.isfinite(b[ok]).mean()
        # Missing ocean-edge tiles are not counted as mountain walls; sectors with <50% coverage get zero relief.
        ann=b[ok];depression=max(0,np.nanmedian(ann)-center)
        sector=[]
        for k in range(16):
            q=ok&(ang>=k*22.5)&(ang<(k+1)*22.5);v=b[q]
            sector.append(max(0,np.nanquantile(v,.9)-center) if len(v) and np.isfinite(v).mean()>=.5 else 0)
        wall=np.quantile(sector,.25);enclosed=np.mean(np.array(sector)>50)
        score=np.clip(wall/200,0,1)*np.clip(depression/150,0,1)
        row += [cov,depression,wall,enclosed,score]
    rows.append(row)
cols=["station","dem90","med2","tpi","floor2","above_floor","local_gate"]+[f"{x}{rad}" for rad in [5,15] for x in ["coverage","depression","wall","enclosure","basin"]]
df=pd.DataFrame(rows,columns=cols)
assert len(df)==147 and np.isfinite(df.select_dtypes("number")).all().all()
df.to_csv(out/"terrain.csv",index=False);print(df.describe().to_string(),flush=True)
