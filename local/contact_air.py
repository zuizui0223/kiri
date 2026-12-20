from pathlib import Path
Path('out').mkdir(exist_ok=True)
"""ERA5 model levels for fixed 09 and 15 JST slots. No species information."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
year,part=map(int,sys.argv[1:])
times=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',inclusive='left',freq='h')
times=times[times.hour.isin([0,6])].to_numpy('datetime64[h]')[part::8]
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
lat=np.arange(29,35.01,.25);lon=np.arange(128,133.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
levels=np.arange(100,138)
print([(k,ds[k].attrs.get('units')) for k in ['temperature','specific_humidity','fraction_of_cloud_cover'] if k in ds])
def fetch(t):
 for trial in range(5):
  try:
   def get(v,timepoint):
    a=ds[v].sel(time=timepoint,hybrid=levels).transpose('hybrid','latitude','longitude').values
    return a[:,iy[:,None],ix].transpose(1,2,0).copy()
   a=np.stack([get(k,t) for k in ['temperature','specific_humidity']])
   assert np.isfinite(a).all()
   return a.astype('f4')
  except Exception as e:
   print(t,str(e)[:250],flush=True)
   if trial==4:raise
   time.sleep(3*(trial+1))
with ThreadPoolExecutor(3) as pool:
 data=[]
 for x in pool.map(fetch,times):
  data.append(x)
  if len(data)%20==0:print(len(data),flush=True)
np.savez_compressed(f'out/air{year}_{part}.npz',t=times,air=np.stack(data),lat=lat,lon=lon,levels=levels)
