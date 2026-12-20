"""Full hourly ERA5 for post-rain windows in Kyushu."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
part=int(sys.argv[1])
uri='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ds=xr.open_zarr(uri,chunks=None,storage_options={'token':'anon'})
lat=np.arange(30,34.01,.25);lon=np.arange(129,132.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
st=np.datetime64('2024-01-01T00','h')
hours=np.array_split(np.arange(st,np.datetime64('2025-01-01T00','h')),16)[part]
fields=['10m_u_component_of_wind','10m_v_component_of_wind']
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
data={'t':hours}
ii=index.searchsorted(hours)
assert (index[ii]==hours).all()
with ThreadPoolExecutor(12) as pool:
 for k in range(2):
  values=[]
  for val in pool.map(fetch,[(k,j) for j in ii]):
   values.append(val)
   if len(values)%1000==0:print(k,len(values))
  a=np.stack(values).astype('f4')
  print(fields[k],len(a),a.min(),a.max(),flush=True)
  data['v'+str(k)]=a
np.savez_compressed(f'wind{part:02}.npz',**data)
