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
ii=np.where((ds.latitude.values>=40)&(ds.latitude.values<=47))[0]
jj=np.where((ds.longitude.values>=137)&(ds.longitude.values<=148))[0]
names=dict(t="2m_temperature",td="2m_dewpoint_temperature",ps="surface_pressure",
 u="10m_u_component_of_wind",v="10m_v_component_of_wind",blh="boundary_layer_height",
 cloud="total_cloud_cover",skin="skin_temperature",temp="temperature",gp="geopotential")
assert set(names.values())<=set(ds.data_vars),set(names.values())-set(ds.data_vars)
def fetch(t):
    for k in range(4):
        try:
            d={}
            for key,name in names.items():
                v=ds[name].sel(time=t)
                if 'level' in v.dims:v=v.sel(level=975)
                d[key]=v.transpose("latitude","longitude").values[np.ix_(ii,jj)].copy()
                assert np.isfinite(d[key]).all(),key
            np.savez_compressed(out/t.strftime("%Y%m%d%H"),lat=ds.latitude.values[ii],
                                lon=ds.longitude.values[jj],**d)
            print(t,flush=True)
            return
        except Exception as e:
            print(str(e)[:240],flush=True)
            if k==3:raise
            time.sleep(2**k)
times=[d+pd.Timedelta(hours=h) for year in (2023,2024,2025)
       for d in pd.date_range(f"{year}-06-01",periods=61) for h in [0,6,18]]
part=int(sys.argv[1])
with cf.ThreadPoolExecutor(5) as pool:list(pool.map(fetch,times[part::12]))
