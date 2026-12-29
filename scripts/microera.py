from realfog import SL,PL,LV
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
part=int(sys.argv[1])
dates=pd.date_range('2021-10-25',periods=730)[part*20:(part+1)*20]
T=[d+pd.Timedelta(hours=h-9) for d in dates for h in range(24)]
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
la=ds.latitude.values;lo=ds.longitude.values
ii=np.flatnonzero((la>=23)&(la<=47));jj=np.flatnonzero((lo>=121)&(lo<=155))
lv=[list(ds.level.values).index(v) for v in LV]
sites=pd.concat([pd.read_csv(d+'/sites.csv') for d in ['match','both','summer']])
mask=np.zeros((len(ii),len(jj)),bool)
i=np.floor((la[ii[0]]-sites.lat)*4).astype(int)
j=np.floor((sites.lon-lo[jj[0]])*4).astype(int)
for u in [-1,0,1,2]:
 for v in [-1,0,1,2]:mask[i+u,j+v]=True
print('retained cells',mask.sum())
def fetch(a):
 t,v=a
 for k in range(5):
  try: 
   data=np.asarray(ds[v].sel(time=np.datetime64(t)).values,np.float32)
   if data.ndim==3:return np.where(mask,data[np.ix_(lv,ii,jj)],0)
   return np.where(mask,data[np.ix_(ii,jj)],0)
  except Exception:
   if k==4:raise
   time.sleep(3+k)
V=['2m_temperature','2m_dewpoint_temperature','total_precipitation','surface_solar_radiation_downwards','surface_thermal_radiation_downwards',SL['u10'],SL['v10']]
assert all(v in ds for v in V),[s for s in ds if 'radiation' in s]
print('units',[(v,ds[v].attrs.get('units')) for v in V])
with ThreadPoolExecutor(8) as pool:
 x=np.empty((len(T),7,len(ii),len(jj)),np.float32)
 for start in range(0,len(T),24):
  print(start,flush=True)
  x[start:start+24]=np.stack(list(pool.map(fetch,[(t,v) for t in T[start:start+24] for v in V]))).reshape(24,7,len(ii),len(jj))
assert len(T) in [480,240] and np.isfinite(x).all()
Path('leaf').mkdir(exist_ok=True)
np.savez_compressed(f'leaf/n{part}.npz',t=np.array(T,'datetime64[s]'),x=x,la=la[ii],lo=lo[jj])
print(part,x.shape)

with ThreadPoolExecutor(6) as pool:
 t18=T[18::24]
 fields={'e_'+k:np.stack(list(pool.map(fetch,[(t,v) for t in t18]))) for k,v in {**SL,**PL}.items()}
 np.savez_compressed(f'leaf/box_{part:02d}.npz',t=np.array(t18,'datetime64[s]'),la=la[ii],lo=lo[jj],**fields)

later=pd.date_range('2023-10-25',periods=380)[part*11:(part+1)*11]
if len(later):
 U=[d+pd.Timedelta(hours=h-9) for d in later for h in range(24)]
 with ThreadPoolExecutor(8) as pool:
  wind=np.stack(list(pool.map(fetch,[(t,v) for t in U for v in V[-2:]]))).reshape(len(U),2,len(ii),len(jj))
 assert np.isfinite(wind).all()
 np.savez_compressed(f'leaf/w{part}.npz',t=np.array(U,'datetime64[s]'),x=wind,la=la[ii],lo=lo[jj])
