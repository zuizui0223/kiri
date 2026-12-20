from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
surf=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
model=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
s=pd.read_csv("frozen/sites.csv")
x=s.LONGITUDE.values;y=s.LATITUDE.values
def nearest(ds):
    return np.abs(ds.latitude.values[:,None]-y).argmin(0),np.abs(ds.longitude.values[:,None]-x).argmin(0)
iy,ix=nearest(surf);my,mx=nearest(model)
def field(ds,k,t,indices,lev=False):
    for attempt in range(5):
        try:
            a=ds[k].sel(time=t)
            if lev:a=a.sel(hybrid=137)
            return a.transpose("latitude","longitude").values[indices]
        except Exception:
            if attempt==4:raise
            time.sleep(3)
def run(day):
    midnight=np.datetime64(day,"h")
    streak=np.zeros(len(s)); longest=streak.copy(); streak05=streak.copy(); longest05=streak.copy()
    total=streak.copy(); count=streak.copy(); diff_sum=streak.copy()
    for lag in range(15,-1,-1):
        t=midnight-np.timedelta64(lag,"h")
        stamp=pd.Timestamp(t)
        decl=np.deg2rad(23.44*np.sin(2*np.pi*(stamp.dayofyear-81)/365.25))
        angle=np.deg2rad(15*(stamp.hour+stamp.minute/60+x/15-12))
        night=np.sin(np.deg2rad(y))*np.sin(decl)+np.cos(np.deg2rad(y))*np.cos(decl)*np.cos(angle)<0
        t2=field(surf,"2m_temperature",t,(iy,ix))
        t137=field(model,"temperature",t,(my,mx),True)
        diff=t137-t2
        assert np.isfinite(diff).all() and np.abs(diff).max()<60
        active=night & (diff>0); active05=night & (diff>=.5)
        streak=(streak+1)*active;longest=np.maximum(longest,streak)
        streak05=(streak05+1)*active05;longest05=np.maximum(longest05,streak05)
        total+=active;count+=night;diff_sum+=np.where(night,diff,0)
    return pd.concat([pd.DataFrame(dict(station=s.station,utc=midnight+np.timedelta64(h,"h"),shallow_hours=longest,shallow05_hours=longest05,shallow_total=total,night_samples=count,shallow_delta=diff_sum/np.maximum(count,1))) for h in [0,6]])
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013]])[int(sys.argv[1])::36]
print(model.temperature.dims,model.hybrid.values[-5:],len(days),flush=True)
with ThreadPoolExecutor(4) as pool:
    tables=[]
    for i,d in enumerate(pool.map(run,days)):
        tables.append(d)
        print(i+1,len(days),flush=True)
pd.concat(tables).to_csv(out/f"shallow{sys.argv[1]}.csv.gz",index=False)
