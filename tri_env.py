import numpy as np,pandas as pd,xarray as xr,time,concurrent.futures as cf,os
os.makedirs('out',exist_ok=True)
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
fields=['2m_temperature','2m_dewpoint_temperature','10m_u_component_of_wind','10m_v_component_of_wind','boundary_layer_height','surface_pressure','low_cloud_cover','temperature','geopotential']
lat=ds.latitude.values;lon=ds.longitude.values
box=[(43,49,4,18),(21,26,119,123),(-56,13,277,297)]
i,j=np.where(np.logical_or.reduce([(lat[:,None]>=a)&(lat[:,None]<=b)&(lon>=c)&(lon<=d) for a,b,c,d in box]))
def fetch(t):
 for k in range(4):
  try:
   a=[]
   for name in fields:
    v=ds[name].sel(time=t)
    if 'level' in v.dims:v=v.sel(level=975)
    a.append(v.transpose('latitude','longitude').values[i,j].copy())
   np.savez_compressed('out/'+t.strftime('%Y%m%d%H')+'.npz',data=a,y=lat[i],x=(lon[j]+180)%360-180,fields=fields)
   print(t)
   return
  except Exception as e:
   print(str(e)[:250])
   if k==3:raise
   time.sleep(2)
import sys
m=int(sys.argv[1])
start=pd.Timestamp(2024,m,1)
times=pd.date_range(start,start+pd.offsets.MonthBegin(),freq='6h',inclusive='left')
with cf.ThreadPoolExecutor(6) as p:list(p.map(fetch,times))
