import xarray as xr,numpy as np,sys,time,json
from concurrent.futures import ThreadPoolExecutor
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
i=int(sys.argv[1]);utc=np.datetime64('2020-07-01T00','h')+np.arange(i*186,(i+1)*186)
v=ds['total_precipitation']
print(v.attrs,flush=True)
assert v.attrs['units']=='m'
lat=np.arange(30,34.01,.25);lon=np.arange(129,132.01,.25)
def fetch(t):
 for k in range(5):
  try:
   x=v.sel(time=t,latitude=lat,longitude=lon).transpose('latitude','longitude').values
   assert np.isfinite(x).all()
   return x
  except Exception:
   if k==4:raise
   time.sleep(2)
with ThreadPoolExecutor(max_workers=5) as pool:
 a=np.array(list(pool.map(fetch,utc)))
print(a.shape,a.min(),a.max())
np.savez_compressed(f'tp_{i}.npz',utc=utc,lat=lat,lon=lon,metres=a,attrs=json.dumps(v.attrs,default=str))
