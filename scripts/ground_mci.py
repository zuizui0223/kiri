import numpy as np,pandas as pd,xarray as xr,sys,time
from pathlib import Path
from scripts import ground_core as mci
from scripts.era5_model_levels import URI
from scripts.era5_model_levels import ALIASES
def select_unique(ds,key):
    [name]=[k for k in ALIASES[key] if k in ds]
    return name
from concurrent.futures import ThreadPoolExecutor
ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
geo=select_unique(ds,"geopotential_m2_s2")
cc=select_unique(ds,"total_cloud_fraction")
ids=[]
for s,n,w,e in [(34,36,-84,-82),(37,39,-81,-79),(40,42,-79,-77),(43,45,-73,-71)]:
    ids.extend(mci.col_id(i,j) for i in range((90+s)*4,(90+n)*4+1) for j in range(w*4,e*4+1))
ids=np.unique(ids)
lon,lat=mci.col_center(ids)
ys=ds.latitude.to_index().get_indexer(lat)
xs=ds.longitude.to_index().get_indexer(lon%360)
assert min(ys.min(),xs.min())>=0
def read(k,t):
    return ds[k].sel(time=t.to_datetime64(),hybrid=mci.LEVELS).transpose("hybrid","latitude","longitude").values[:,ys,xs]
ts=[t for t in mci.slots([2023,2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
Path("out").mkdir(exist_ok=True)
with ThreadPoolExecutor(2) as pool:
    for t in ts[int(sys.argv[1])::16]:
        for attempt in range(3):
            try:
                x=pool.submit(read,geo,t)
                c=read(cc,t)
                h=x.result()/9.80665
                assert np.isfinite(h).all() and (np.diff(h,axis=0)<0).all()
                np.savez_compressed("out/"+t.strftime("%Y%m%d%H")+".npz",ids=ids,h=h,c=c)
                print(t,np.isfinite(c).mean(),flush=True)
                break
            except Exception:
                if attempt==2:raise
                time.sleep(5)
