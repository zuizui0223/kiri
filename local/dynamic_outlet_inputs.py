from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,time
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
surf=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
model=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
s=pd.read_csv("frozen/sites.csv")
x=s.LONGITUDE.values;y=s.LATITUDE.values
def nearest(ds):
    return np.abs(ds.latitude.values[:,None]-y).argmin(0),np.abs(ds.longitude.values[:,None]-x).argmin(0)
iy,ix=nearest(surf);my,mx=nearest(model)
levels=[137,136,135,133,130,126,122]
def field(ds,k,t,indices,lev=None):
    for attempt in range(5):
        try:
            a=ds[k].sel(time=t)
            if lev is not None:a=a.sel(hybrid=lev)
            return a.transpose("latitude","longitude").values[indices]
        except Exception:
            if attempt==4:raise
            time.sleep(3)
def run(day):
    midnight=np.datetime64(day,"h")
    profiles=[]
    for lag in [9,6]: # local midnight and 03 JST preceding observation
        t=midnight-np.timedelta64(lag,"h")
        t2=field(surf,"2m_temperature",t,(iy,ix))
        u=field(surf,"10m_u_component_of_wind",t,(iy,ix))
        v=field(surf,"10m_v_component_of_wind",t,(iy,ix))
        T=np.array([field(model,"temperature",t,(my,mx),lev) for lev in levels])
        H=np.array([field(model,"geopotential",t,(my,mx),lev)/9.80665 for lev in levels])
        # Model-level 137 is approximately 10 m AGL; differences are obtained from geopotential.
        H=H-H[0]+10.
        assert np.all(np.diff(H,axis=0)>0) and np.isfinite(T).all()
        depth=np.zeros(len(s));strength=depth.copy();on=T[0]>t2
        for k in range(len(levels)):
            if k:on=on&(T[k]>T[k-1]-.05)&(T[k]>t2)
            depth=np.where(on,H[k],depth)
            strength=np.where(on,np.maximum(T[k]-t2,strength),strength)
        profiles.append((depth,strength,u,v))
    a,b=profiles
    use=b[0]>a[0]
    depth=np.where(use,b[0],a[0]);strength=np.where(use,b[1],a[1])
    # Wind from the selected inversion snapshot, average for no layer case.
    u=np.where(depth>0,np.where(use,b[2],a[2]),(a[2]+b[2])/2)
    v=np.where(depth>0,np.where(use,b[3],a[3]),(a[3]+b[3])/2)
    return pd.concat([pd.DataFrame(dict(station=s.station,utc=midnight+np.timedelta64(h,"h"),depth=depth,strength=strength,night_u=u,night_v=v,depth00=a[0],depth03=b[0])) for h in [0,6]])
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013]])[int(sys.argv[1])::36]
print(model.temperature.dims,model.geopotential.dims,model.hybrid.values[-5:],flush=True)
with ThreadPoolExecutor(4) as pool:
    tables=[]
    for i,d in enumerate(pool.map(run,days)):
        tables.append(d)
        print(i+1,len(days),flush=True)
z=pd.concat(tables)
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"outlet{sys.argv[1]}.csv.gz",index=False)
