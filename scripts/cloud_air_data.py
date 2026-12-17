"""ERA5 weather at 18 UTC for every retained satellite snapshot."""
import sys,time
import numpy as np,pandas as pd,xarray as xr
from pathlib import Path
from scripts.era5_physical_field import SURFACE
ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
d=pd.read_csv("data/sites.csv.gz").drop_duplicates("cell").sort_values("cell")
dates=np.load("data/detections.npz")["dates"][int(sys.argv[1])::12]
iy=(360-d.ilat).to_numpy(int)
ix=d.ilon.to_numpy(int)%1440
np.testing.assert_allclose(ds.latitude.values[iy],d.ilat/4)
np.testing.assert_allclose(ds.longitude.values[ix],360+d.ilon/4)
Path("out").mkdir(exist_ok=True)
levels=[925,850,700]
cc=next((v for v in ["fraction_of_cloud_cover","cloud_cover","cloud_fraction"] if v in ds and "level" in ds[v].dims),None)
keys=["specific_humidity","temperature",cc or "low_cloud_cover","surface_pressure"]
print("CLOUD_FIELDS",[v for v in ds if "cloud" in v],flush=True)
print("PROFILE",keys,[(ds[k].dims,ds[k].attrs.get("units"),ds[k].encoding.get("chunks")) for k in keys],flush=True)
def extract(k,ts):
    z=ds[k].sel(time=ts)
    if "level" not in z.dims:return z.transpose("latitude","longitude").values[iy,ix,None]
    return z.sel(level=levels).transpose("latitude","longitude","level").values[iy,ix,:]
for date in dates:
    ts=(pd.Timestamp(str(date))+pd.Timedelta(hours=18)).to_datetime64()
    for attempt in range(4):
        try:
            x=np.concatenate([extract(k,ts) for k in keys],axis=1)
            assert np.isfinite(x).all()
            np.savez("out/"+str(date)+".npz",cell=d.cell.values,x=x,keys=keys,levels=levels)
            print(date,len(x),flush=True)
            break
        except Exception:
            if attempt==3:raise
            time.sleep(4*(attempt+1))
