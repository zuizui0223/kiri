"""Kyushu: hourly rain and overpass meteorology, 2018-25, ERA5 ARCO."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
part=int(sys.argv[1])
d=pd.read_csv('scenes.csv')
hits=np.unique(pd.to_datetime(d.datetime,utc=True,format='ISO8601').dt.round('h').dt.tz_localize(None).to_numpy('datetime64[h]'))
assert len(hits)==1364
uri='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
ds=xr.open_zarr(uri,chunks=None,storage_options={'token':'anon'})
lat=np.arange(30,34.01,.25);lon=np.arange(129,132.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
st=np.datetime64('2018-01-01T00','h')
hours=np.array_split(np.arange(st,np.datetime64('2026-01-01T00','h')),16)[part]
cloud=np.unique((hits[:,None]-np.arange(6)).ravel())
fields=['2m_temperature','2m_dewpoint_temperature','surface_solar_radiation_downwards','total_cloud_cover','total_precipitation']
arrays=[ds[k].transpose('time','latitude','longitude') for k in fields]
print([(v.name,v.attrs.get('units'),v.encoding.get('chunks')) for v in arrays])
assert arrays[2].attrs['units']=='J m**-2' and arrays[4].attrs['units']=='m'
index=ds.time.values.astype('datetime64[h]')
def fetch(job):
 k,j=job
 for attempt in range(6):
  try:
   a=arrays[k].isel(time=int(j)).values[iy[:,None],ix].copy()
   if not np.isfinite(a).all():raise ValueError('nonfinite')
   return a
  except Exception as e:
   print(k,j,str(e)[:140],flush=True)
   if attempt==5:raise
   time.sleep(2**attempt)
data={}
with ThreadPoolExecutor(10) as pool:
 for k,t in enumerate([np.intersect1d(hours,hits)]*3+[np.intersect1d(hours,cloud),hours]):
  ii=index.searchsorted(t)
  assert (index[ii]==t).all()
  values=[]
  for val in pool.map(fetch,[(k,j) for j in ii]):
   values.append(val)
   if len(values)%500==0:print(k,len(values))
  a=np.stack(values).astype('f4')
  print(fields[k],len(a),a.min(),a.max(),flush=True)
  data['t'+str(k)]=t
  data['v'+str(k)]=a
np.savez_compressed(f'weather{part:02}.npz',**data)
