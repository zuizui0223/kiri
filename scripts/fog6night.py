from fog6era import slots
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
part=int(sys.argv[1])
T=[t+pd.Timedelta(hours=k) for t in slots(part,9) if t.hour==9 for k in range(12)]
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
la=ds.latitude.values;lo=ds.longitude.values
ii=np.flatnonzero((la>=23)&(la<=47));jj=np.flatnonzero((lo>=121)&(lo<=155))
def fetch(a):
 t,v=a
 for k in range(5):
  try:return np.asarray(ds[v].sel(time=np.datetime64(t)).values,np.float32)[np.ix_(ii,jj)]
  except Exception:
   if k==4:raise
   time.sleep(3+k)
V=['2m_temperature','2m_dewpoint_temperature','total_precipitation']
with ThreadPoolExecutor(8) as pool:
 x=np.stack(list(pool.map(fetch,[(t,v) for t in T for v in V]))).reshape(len(T),3,len(ii),len(jj))
assert len(T)==240 and np.isfinite(x).all()
Path('night').mkdir(exist_ok=True)
np.savez_compressed(f'night/n{part}.npz',t=np.array(T,'datetime64[s]'),x=x,la=la[ii],lo=lo[jj])
print(part,x.shape)
