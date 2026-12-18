import sys,numpy as np,pandas as pd,xarray as xr,time
from scripts import ground_core as mci
from scripts.era5_model_levels import URI,ALIASES
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
boxes={'Sierra':(36,41,-122,-118),'SouthCA':(32,35.9,-120,-116),'Utah':(37,42,-114,-110),'Idaho':(42,45,-117,-113),'Arizona':(32,36,-113,-109),'NewMexico':(32,37,-108,-104)}
if __name__=='__main__':
 ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
 keys=[next(k for k in opts if k in ds) for opts in [ALIASES[x] for x in ['geopotential_m2_s2','total_cloud_fraction','temperature_K','specific_humidity_kg_kg']]+[['u_component_of_wind','u'],['v_component_of_wind','v']]]
 ids=np.unique([mci.col_id(i,j) for s,n,w,e in boxes.values() for i in range((90+s)*4,int((90+n)*4)+2) for j in range(w*4,e*4+2)])
 lon,lat=mci.col_center(ids)
 ys=ds.latitude.to_index().get_indexer(lat);xs=ds.longitude.to_index().get_indexer(lon%360)
 assert min(ys.min(),xs.min())>=0
 Path('out').mkdir(exist_ok=True)
 ts=[t for t in mci.slots([2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
 def read(k):
  for a in range(3):
   try:
    return ds[k].sel(time=t.to_datetime64(),hybrid=mci.LEVELS if k in keys[:2] else np.arange(115,138)).transpose("hybrid","latitude","longitude").values[:,ys,xs]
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
