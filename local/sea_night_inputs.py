from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
s=pd.read_csv("frozen/sites.csv")
x=s.LONGITUDE.values;y=s.LATITUDE.values
lat=ds.latitude.values;lon=ds.longitude.values
def nearest(x,y):
    return np.abs(lat[:,None]-y.ravel()).argmin(0).reshape(y.shape),np.abs(lon[:,None]-x.ravel()).argmin(0).reshape(x.shape)
iy,ix=nearest(x,y)
def field(k,t=None,levels=None):
    for attempt in range(5):
        try:
            a=ds[k]
            if "time" in a.dims:a=a.sel(time=t)
            if levels is not None:a=a.sel(level=levels)
            return a.transpose(...,"latitude","longitude").values
        except Exception:
            if attempt==4:raise
            time.sleep(3)
mask=field("land_sea_mask",np.datetime64("2008-01-01T00"))
def run(day):
    midnight=np.datetime64(day,"h")
    flux=[]; inversions=[]
    for lag in range(15,-1,-1):
        t=midnight-np.timedelta64(lag,"h")
        stamp=pd.Timestamp(t)-pd.Timedelta(minutes=30)
        decl=np.deg2rad(23.44*np.sin(2*np.pi*(stamp.dayofyear-81)/365.25))
        angle=np.deg2rad(15*(stamp.hour+stamp.minute/60+x/15-12))
        night=np.sin(np.deg2rad(y))*np.sin(decl)+np.cos(np.deg2rad(y))*np.cos(decl)*np.cos(angle)<0
        flux.append(np.where(night,-field("surface_net_thermal_radiation",t)[iy,ix]/1e6,0))
        # Free air at two pressure levels bracketing a layer just above terrain.
        levels=np.array([1000,975,950,925,900,875,850,825,800])
        layer=field("temperature",t,levels)[:,iy,ix]
        idx=np.abs(levels[:,None]-1013.25*np.exp(-(s.ELEVATION.values+70)/8430)).argmin(0).clip(0,len(levels)-2)
        jj=np.arange(len(s))
        inversions.append(night & (layer[idx+1,jj]>layer[idx,jj]))
    streak=np.zeros(len(s));longest=streak.copy()
    for active in inversions:
        streak=(streak+1)*active
        longest=np.maximum(longest,streak)
    tables=[]
    for hour in [0,6]:
        t=midnight+np.timedelta64(hour,"h")
        u=field("10m_u_component_of_wind",t)[iy,ix];v=field("10m_v_component_of_wind",t)[iy,ix]
        speed=np.hypot(u,v)
        distance=np.minimum(120000,3*3600*speed)
        steps=(np.arange(24)+.5)/24
        X=x[:,None]-steps*(distance*u/np.maximum(.01,speed)/(111320*np.cos(np.radians(y))))[:,None]
        Y=y[:,None]-steps*(distance*v/np.maximum(.01,speed)/111320)[:,None]
        a,b=nearest(X,Y)
        sea=mask[a,b]<.5
        st=field("sea_surface_temperature",t)[a,b]
        dew=field("2m_dewpoint_temperature",t)[a[:,-1],b[:,-1]]
        valid=sea&np.isfinite(st)
        n=valid.sum(1)
        delta=np.where(valid,dew[:,None]-st,0).sum(1)/np.maximum(n,1)
        tabs=pd.DataFrame(dict(station=s.station,utc=t,fetch_km=distance/1000*valid.mean(1),dew_minus_sst=delta,cooling=np.sum(flux,axis=0),inv_hours=longest))
        tables.append(tabs)
    return pd.concat(tables)
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013]])[int(sys.argv[1])::36]
with ThreadPoolExecutor(4) as pool:d=pd.concat(list(pool.map(run,days)))
assert np.isfinite(d.select_dtypes("number")).all().all()
d.to_csv(out/f"inputs{sys.argv[1]}.csv.gz",index=False)
