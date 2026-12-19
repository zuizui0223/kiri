"""No METAR or satellite data enter profile extraction."""
import concurrent.futures as cf
import sys,time
import pandas as pd
import numpy as np
import xarray as xr
from pathlib import Path

out=Path("out")
out.mkdir(exist_ok=True)
sites=pd.read_csv("saturation/sites.csv")
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
                chunks=None,storage_options={"token":"anon"})
ii=np.abs(ds.latitude.values[:,None]-sites.lat.values).argmin(0)
jj=np.abs(ds.longitude.values[:,None]-sites.lon.values).argmin(0)
levels=[1000,975,950,925,900,850,700,500]
names=dict(t="2m_temperature",td="2m_dewpoint_temperature",ps="surface_pressure",lcc="low_cloud_cover")
print(ds.specific_humidity.attrs,ds.level.values,flush=True)
def fetch(t):
    for k in range(4):
        try:
            a=sites.copy()
            a["utc"]=t.isoformat()+"+00:00"
            def sample(name,p=None):
                v=ds[name].sel(time=t)
                if p is not None:v=v.sel(level=p)
                return v.transpose("latitude","longitude").values[ii,jj].copy()
            for name,var in names.items():a[name]=sample(var)
            for p in levels:
                q=sample("specific_humidity",p)
                tc=sample("temperature",p)-273.15
                a[f"rh{p}"]=100*p*q/(.622+.378*q)/(6.112*np.exp(17.67*tc/(tc+243.5)))
                if p>=850:a[f"z{p}"]=sample("geopotential",p)/9.80665
            assert a.notna().all().all()
            print(t,round(a.rh975.mean(),2),flush=True)
            return a
        except Exception as e:
            print(str(e)[:240],flush=True)
            if k==3:raise
            time.sleep(2**k)
times=[d+pd.Timedelta(hours=h) for year in (2024,2025)
       for d in pd.date_range(f"{year}-06-01",periods=20 if year==2024 else 61,
                              freq="3D" if year==2024 else "D")
       for h in ([0,18] if year==2024 else [0,6,18])]
part=int(sys.argv[1])
with cf.ThreadPoolExecutor(5) as pool:
    pd.concat(pool.map(fetch,times[part::8])).to_csv(out/f"part{part}.csv",index=False)
