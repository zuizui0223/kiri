from pathlib import Path
import sys,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd,xarray as xr
out=Path("out");out.mkdir(exist_ok=True)
s=pd.read_csv("frozen/sites.csv")
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
ii=np.abs(ds.latitude.values[:,None]-s.LATITUDE.values).argmin(0)
jj=np.abs((ds.longitude.values[:,None]-s.LONGITUDE.values+180)%360-180).argmin(0)
def f(k,t):
    for attempt in range(5):
        try:return ds[k].sel(time=np.datetime64(t)).transpose("latitude","longitude").values[ii,jj]
        except Exception:
            if attempt==4:raise
            time.sleep(2)
def run(day):
    t=pd.Timestamp(day)
    # Window is 18:00–06:00 JST before 00 UTC of the evaluation day.
    e=t-pd.Timedelta(hours=15);m=t-pd.Timedelta(hours=3)
    te=f("2m_temperature",e);de=f("2m_dewpoint_temperature",e)
    tm=f("2m_temperature",m);dm=f("2m_dewpoint_temperature",m)
    q=-np.sum([f("surface_net_thermal_radiation",t-pd.Timedelta(hours=k)) for k in range(3,15)],axis=0)/1e6
    return [(r.station,t,te[i],de[i],tm[i],dm[i],q[i]) for i,r in enumerate(s.itertuples())]
days=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr}-12-31").values for yr in [2008,2013]])[int(sys.argv[1])::24]
with ThreadPoolExecutor(4) as pool:
    vals=[]
    for i,r in enumerate(pool.map(run,days)):
        vals+=r;print(i+1,len(days),flush=True)
z=pd.DataFrame(vals,columns=["station","day","te","de","tm","dm","qnight"])
assert np.isfinite(z.select_dtypes("number")).all().all()
z.to_csv(out/f"night{sys.argv[1]}.csv.gz",index=False)
