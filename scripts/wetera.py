"""Hourly Japanese subset of ARCO ERA5, two independent 72 h spells per month."""
import sys, numpy as np, xarray as xr, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
m=int(sys.argv[1])
url='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ds=xr.open_zarr(url,chunks=None,storage_options={'token':'anon'})
V=['2m_temperature','2m_dewpoint_temperature','cloud_base_height','low_cloud_cover','surface_solar_radiation_downwards']
la=ds.latitude.values;lo=ds.longitude.values
ii=np.where((la>=23)&(la<=47))[0];jj=np.where((lo>=121)&(lo<=149))[0]
def field(v,t):
 for k in range(6):
  try:
   x=ds[v]
   if 'time' in x.dims:x=x.sel(time=t)
   return x.values[np.ix_(ii,jj)].astype('f4')
  except Exception:
   if k==5:raise
   time.sleep(2**k)
for v in V:print(v,ds[v].attrs.get('units'),ds[v].dims)
T=np.concatenate([np.datetime64(f'{y}-{m:02d}-{day:02d}T00','h')+np.arange(72) for y,day in [(2023,7),(2024,20)]])
z=field('geopotential_at_surface',T[0])/9.80665
with ThreadPoolExecutor(8) as pool:
 def one(a):return field(*a)
 X=np.asarray(list(pool.map(one,[(v,t) for t in T for v in V]))).reshape(len(T),len(V),len(ii),len(jj))
for k,v in enumerate(V):
 a=X[:,k];print(v,np.nanpercentile(a,[0,50,99,100]),np.isfinite(a).mean())
 assert np.isfinite(a).mean()>(.01 if k==2 else .98)
Path('met').mkdir(exist_ok=True)
np.savez_compressed(f'met/m{m}.npz',X=X,z=z,t=T,lat=la[ii],lon=lo[jj])
