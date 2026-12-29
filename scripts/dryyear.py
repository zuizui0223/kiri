from realfog import SL,PL,LV
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
part=int(sys.argv[1])
dates=pd.date_range('2023-10-25',periods=380)[part*20:(part+1)*20]
T=[d+pd.Timedelta(hours=h-9) for d in dates for h in range(24)]
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
la=ds.latitude.values;lo=ds.longitude.values
ii=np.flatnonzero((la>=23)&(la<=47));jj=np.flatnonzero((lo>=121)&(lo<=155))
lv=[list(ds.level.values).index(v) for v in LV]
def fetch(a):
 t,v=a
 for k in range(5):
  try: 
   data=np.asarray(ds[v].sel(time=np.datetime64(t)).values,np.float32)
   if data.ndim==3:return data[np.ix_(lv,ii,jj)]
   return data[np.ix_(ii,jj)]
  except Exception:
   if k==4:raise
   time.sleep(3+k)
V=['2m_temperature','2m_dewpoint_temperature','total_precipitation','surface_solar_radiation_downwards','surface_thermal_radiation_downwards']
assert all(v in ds for v in V),[s for s in ds if 'radiation' in s]
print('units',[(v,ds[v].attrs.get('units')) for v in V])
with ThreadPoolExecutor(8) as pool:
 x=np.empty((len(T),5,len(ii),len(jj)),np.float32)
 for start in range(0,len(T),24):
  print(start,flush=True)
  x[start:start+24]=np.stack(list(pool.map(fetch,[(t,v) for t in T[start:start+24] for v in V]))).reshape(24,5,len(ii),len(jj))
assert len(T)==480 and np.isfinite(x).all()
Path('leaf').mkdir(exist_ok=True)
np.savez_compressed(f'leaf/n{part}.npz',t=np.array(T,'datetime64[s]'),x=x,la=la[ii],lo=lo[jj])
print(part,x.shape)

with ThreadPoolExecutor(6) as pool:
 t18=T[18::24]
 fields={'e_'+k:np.stack(list(pool.map(fetch,[(t,v) for t in t18]))) for k,v in {**SL,**PL}.items()}
 np.savez_compressed(f'leaf/box_{part:02d}.npz',t=np.array(t18,'datetime64[s]'),la=la[ii],lo=lo[jj],**fields)
