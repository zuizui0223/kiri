"""Pin ERA5 cell histories independently of report availability at lag times."""
from pathlib import Path
import time,sys
import numpy as np
import pandas as pd
import xarray as xr
from concurrent.futures import ThreadPoolExecutor
from scripts.era5_physical_field import SURFACE
from scripts.surface_thermo_benchmark import FIELDS

def run(k):
    key=["slot","era5_native_lat","era5_native_lon"]
    fields=list(FIELDS)
    d=pd.concat([pd.read_csv(p,usecols=key+fields) for p in
                 sorted(Path("data").glob("*/surface_route_pairs.csv.gz"))],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True)
    d=d.drop_duplicates(key)
    h=pd.concat([d[key].assign(slot=d.slot-pd.Timedelta(hours=j)) for j in [6,12]]).drop_duplicates()
    h=h.merge(d,on=key,how="left",validate="one_to_one")
    slots=sorted(h.slot.unique())[k::8]
    h=h[h.slot.isin(slots)].reset_index(drop=True)
    print("PLAN",len(h),len(slots),h[fields].isna().any(axis=1).sum(),flush=True)
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    vars={name:next(x for x in FIELDS[name] if x in ds.data_vars) for name in fields}
    lat,lon=ds.latitude.values,ds.longitude.values
    iy=np.rint((h.era5_native_lat-lat[0])/(lat[1]-lat[0])).to_numpy(int)
    ix=np.rint((h.era5_native_lon-lon[0])/(lon[1]-lon[0])).to_numpy(int)%len(lon)
    assert np.allclose(lat[iy],h.era5_native_lat) and np.max(abs((lon[ix]-h.era5_native_lon+180)%360-180))<1e-5
    def fetch(item):
        ts,q=item
        stamp=np.datetime64(ts.tz_convert(None),"s")
        rows=q.index.to_numpy()
        data={}
        for col,var in vars.items():
            for trial in range(4):
                try:
                    a=ds[var].sel(time=stamp).transpose("latitude","longitude").values
                    data[col]=a[iy[rows],ix[rows]]
                    break
                except Exception:
                    if trial==3:raise
                    time.sleep(2**trial)
        return rows,np.column_stack(list(data.values()))
    todo=[(ts,q) for ts,q in h.groupby("slot") if q[fields].isna().any().any()]
    with ThreadPoolExecutor(4) as pool:
        for i,(rows,values) in enumerate(pool.map(fetch,todo)):
            saved=h.loc[rows,fields].to_numpy()
            ok=np.isfinite(saved)
            np.testing.assert_allclose(saved[ok],values[ok],atol=.001,rtol=1e-5)
            h.loc[rows,fields]=values
            if i%10==0:print("UTC",i,len(todo),flush=True)
    assert np.isfinite(h[fields]).all().all()
    Path("out").mkdir(exist_ok=True)
    h.to_csv(f"out/lag{k}.csv.gz",index=False)
    print("HISTORY",len(h),len(todo),len(slots))

if __name__=="__main__":
    run(int(sys.argv[1]))
