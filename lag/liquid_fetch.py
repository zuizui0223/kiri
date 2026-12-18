import sys,numpy as np,pandas as pd,xarray as xr,time
from scripts import ground_core as mci
from scripts.era5_model_levels import URI,ALIASES
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
if __name__=='__main__':
 ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
 keys=[next(k for k in ALIASES[x] if k in ds) for x in ['geopotential_m2_s2','total_cloud_fraction','temperature_K','liquid_kg_kg']]
 sites=pd.concat([pd.read_csv('lag/'+f+'.csv')[['lat','lon']] for f in ['wet_sites','ext_train_coords']])
 ids=np.unique(mci.bilinear_corners(sites.lon,sites.lat)[0])
 lon,lat=mci.col_center(ids)
 ys=ds.latitude.to_index().get_indexer(lat);xs=ds.longitude.to_index().get_indexer(lon%360)
 assert min(ys.min(),xs.min())>=0
 Path('out').mkdir(exist_ok=True)
 ts=[t for t in mci.slots([2023,2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
 def read(k):
  for a in range(3):
   try:
    return ds[k].sel(time=t.to_datetime64(),hybrid=mci.LEVELS).transpose("hybrid","latitude","longitude").values[:,ys,xs]
   except Exception:
    if a==2:raise
    time.sleep(4)
 with ThreadPoolExecutor(2) as pool:
  for t in ts[int(sys.argv[1])::12]:
   try:
    h,c,*v=pool.map(read,keys)
    np.savez_compressed(t.strftime('out/p%Y%m%d%H.npz'),ids=ids,h=h/9.80665,c=c,v=np.stack(v))
    print(t,flush=True)
   except Exception as e: print(str(e)[:150],flush=True)
