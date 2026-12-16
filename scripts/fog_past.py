import sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scripts.era5_model_levels import URI,ALIASES
from kiri.era5_physics import LEVELS,G
from scripts.era5_station_profiles import grid_index

k=int(sys.argv[1])
d=pd.concat([pd.read_csv(f"history/lag{i}.csv.gz") for i in range(8)])
d.slot=pd.to_datetime(d.slot,utc=True)
ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
fields=[next(v for v in ALIASES[key] if v in ds) for key in ["geopotential_m2_s2","total_cloud_fraction"]]
rows=[]
for ts,q in list(d.groupby("slot"))[k::12]:
    iy,ix=grid_index(q.era5_native_lat,q.era5_native_lon,ds.latitude.values,ds.longitude.values)
    vals=[]
    for v in fields:
        for attempt in range(4):
            try:
                a=ds[v].sel(time=ts.tz_convert(None).to_datetime64(),hybrid=LEVELS).transpose("hybrid","latitude","longitude")
                vals.append(a.values[:,iy,ix].T.copy())
                break
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
    h,c=vals
    h=h/G
    assert (np.diff(h,axis=1)<0).all() and np.isfinite(c).all()
    rows.append(pd.concat([q.reset_index(drop=True),pd.DataFrame(np.column_stack([h,c]),columns=[f"{v}{i}" for v in "hc" for i in range(18)])],axis=1))
    print(ts,len(q),flush=True)
Path("out").mkdir(exist_ok=True)
pd.concat(rows).to_csv(f"out/profile{k}.csv.gz",index=False)
