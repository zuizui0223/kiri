"""ERA5 weather at 18 UTC for every retained satellite snapshot."""
import sys,time
import numpy as np,pandas as pd,xarray as xr
from pathlib import Path
from scripts.era5_physical_field import SURFACE
ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
d=pd.read_csv("data/sites.csv.gz").drop_duplicates("cell").sort_values("cell")
dates=np.load("data/detections.npz")["dates"][int(sys.argv[1])::8]
iy=(360-d.ilat).to_numpy(int)
ix=d.ilon.to_numpy(int)%1440
np.testing.assert_allclose(ds.latitude.values[iy],d.ilat/4)
np.testing.assert_allclose(ds.longitude.values[ix],360+d.ilon/4)
Path("out").mkdir(exist_ok=True)
keys=["10m_u_component_of_wind","10m_v_component_of_wind","2m_temperature","2m_dewpoint_temperature"]
for date in dates:
    ts=(pd.Timestamp(str(date))+pd.Timedelta(hours=18)).to_datetime64()
    for attempt in range(4):
        try:
            x=np.stack([ds[k].sel(time=ts).transpose("latitude","longitude").values[iy,ix] for k in keys],axis=1)
            assert np.isfinite(x).all()
            np.savez("out/"+str(date)+".npz",cell=d.cell.values,x=x)
            print(date,len(x),flush=True)
            break
        except Exception:
            if attempt==3:raise
            time.sleep(4*(attempt+1))
