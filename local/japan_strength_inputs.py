from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("frozen/sites.csv")
surf=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
model=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
def nearest(ds):
    return np.abs(ds.latitude.values[:,None]-s.LATITUDE.values).argmin(0),np.abs((ds.longitude.values[:,None]-s.LONGITUDE.values+180)%360-180).argmin(0)
si=nearest(surf);mi=nearest(model)
assert np.max(np.abs((surf.longitude.values[si[1]]-s.LONGITUDE.values+180)%360-180))<=.126
lev=[137,136,135,133,130,126,122,118,114]
zlevels=np.array([0.,30,60,100,200,350,500])
def f(ds,k,t,indices,l=None):
    for attempt in range(5):
        try:
            a=ds[k].sel(time=np.datetime64(t))
            if l is not None:a=a.sel(hybrid=l)
            return a.transpose("latitude","longitude").values[indices]
        except Exception:
            if attempt==4:raise
            time.sleep(1)
def extrap(h,T,target):
    v=np.interp(target,h,T)
    return np.where(target<h[0],T[0]-.0065*(target-h[0]),v)
def run(day):
    t=pd.Timestamp(day)
    rad=[np.maximum(0,-f(surf,"surface_net_thermal_radiation",t-pd.Timedelta(hours=k),si))/1e6 for k in range(6,15)]
    rows=[]
    for lag in [9,6]:
        htime=t-pd.Timedelta(hours=lag)
        T=np.array([f(model,"temperature",htime,mi,l) for l in lev])
        H=np.array([f(model,"geopotential",htime,mi,l)/9.80665 for l in lev])
        t2=f(surf,"2m_temperature",htime,si)
        u=f(surf,"10m_u_component_of_wind",htime,si);v=f(surf,"10m_v_component_of_wind",htime,si)
        radiation=np.sum(rad[lag-6:lag],axis=0)
        for i,r in enumerate(s.itertuples()):
            h=np.r_[H[0,i]-8,H[:,i]];tt=np.r_[t2[i],T[:,i]]
            assert np.all(np.diff(h)>0)
            raw=extrap(h,tt,h[0]+zlevels)
            alt=extrap(h,tt,r.ELEVATION+zlevels)
            rows.append([r.station,t,lag,r.ELEVATION,h[0]-2,radiation[i],np.hypot(u[i],v[i]),*raw,*alt])
    return rows
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013]])[int(sys.argv[1])::36]
with ThreadPoolExecutor(4) as pool:
    vals=[]
    for i,r in enumerate(pool.map(run,days)):
        vals+=r;print(i+1,len(days),flush=True)
z=pd.DataFrame(vals,columns=["station","day","lag","elev","era_elev","radiation","wind",*[f"raw_{int(h)}" for h in zlevels],*[f"alt_{int(h)}" for h in zlevels]])
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"strength{sys.argv[1]}.csv.gz",index=False)
