from pathlib import Path
Path('out').mkdir(exist_ok=True)
"""ERA5 fraction profiles at actual nearest S2 hours. No species information."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
part=int(sys.argv[1])
times=pd.date_range('2024-01-01','2025-01-01',inclusive='left',freq='h')
times=times[times.hour.isin([0,6,18,21])].to_numpy('datetime64[h]')[part::10]
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
lat=np.arange(29,35.01,.25);lon=np.arange(128,133.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
levels=np.arange(100,138)
print(len(times),times[[0,-1]],ds.time.values[-1],flush=True)
def fetch(t):
 for trial in range(5):
  try:
   def get(v):
    a=ds[v].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
    return a[:,iy[:,None],ix].transpose(1,2,0).copy()
   h=get('geopotential')/9.80665
   f=get('fraction_of_cloud_cover')
   assert np.isfinite(h).all() and np.all(np.diff(h,axis=-1)<0) and f.min()>=-.0001 and f.max()<=1.0001
   return np.stack([h,np.clip(f,0,1)]).astype('f4')
  except Exception as e:
   print(t,str(e)[:250],flush=True)
   if trial==4:raise
   time.sleep(3*(trial+1))
with ThreadPoolExecutor(3) as pool:
 data=[]
 for x in pool.map(fetch,times):
  data.append(x)
  if len(data)%20==0:print(len(data),flush=True)
np.savez_compressed(f'out/profile{part}.npz',t=times,data=np.stack(data),lat=lat,lon=lon,levels=levels)

"""Full hourly ERA5 for post-rain windows in Kyushu."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
part=int(sys.argv[1])
uri='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ds=xr.open_zarr(uri,chunks=None,storage_options={'token':'anon'})
lat=np.arange(29,35.01,.25);lon=np.arange(128,133.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
hours=times
ev=''
fields=['2m_temperature','2m_dewpoint_temperature','10m_u_component_of_wind','10m_v_component_of_wind','boundary_layer_height','low_cloud_cover','total_precipitation']
arrays=[ds[k].transpose('time','latitude','longitude') for k in fields]
print([(v.name,v.attrs.get('units'),v.encoding.get('chunks')) for v in arrays])

index=ds.time.values.astype('datetime64[h]')
def fetch(job):
 k,j=job
 for attempt in range(7):
  try:
   a=arrays[k].isel(time=int(j)).values[iy[:,None],ix].copy()
   if not np.isfinite(a).all():raise ValueError('nonfinite')
   return a
  except Exception as e:
   print(k,j,str(e)[:140],flush=True)
   if attempt==6:raise
   time.sleep(2**attempt)
data={'t':hours,'ev':ev}
ii=index.searchsorted(hours)
assert (index[ii]==hours).all()
with ThreadPoolExecutor(12) as pool:
 for k in range(len(fields)):
  values=[]
  for val in pool.map(fetch,[(k,j) for j in ii]):
   values.append(val)
   if len(values)%1000==0:print(k,len(values))
  a=np.stack(values).astype('f4')
  print(fields[k],len(a),a.min(),a.max(),flush=True)
  data['v'+str(k)]=a
np.savez_compressed(f'out/surface{part}.npz',fields=fields,**data)
