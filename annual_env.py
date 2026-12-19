import numpy as np,pandas as pd,xarray as xr,time,concurrent.futures as cf,os
os.makedirs('out',exist_ok=True)
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
fields=['2m_temperature','2m_dewpoint_temperature','10m_u_component_of_wind','10m_v_component_of_wind','boundary_layer_height','surface_pressure','low_cloud_cover','temperature','geopotential']
lat=ds.latitude.values;lon=ds.longitude.values
i=np.flatnonzero((lat>=23)&(lat<=46));j=np.flatnonzero((lon>=122)&(lon<=147))
def fetch(t):
 for k in range(4):
  try:
   a=[]
   for name in fields:
    v=ds[name].sel(time=t)
    if 'level' in v.dims:v=v.sel(level=975)
    a.append(v.transpose('latitude','longitude').values[np.ix_(i,j)].copy())
   np.savez_compressed('out/'+t.strftime('%Y%m%d%H')+'.npz',data=a,y=lat[i],x=lon[j],fields=fields)
   print(t)
   return
  except Exception as e:
   print(str(e)[:250])
   if k==3:raise
   time.sleep(2)
import sys
m=int(sys.argv[1])
start=pd.Timestamp(2025,m,1)
times=pd.date_range(start,start+pd.offsets.MonthBegin(),freq='6h',inclusive='left')-pd.Timedelta(hours=6)
with cf.ThreadPoolExecutor(6) as p:list(p.map(fetch,times))
