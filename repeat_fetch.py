import sys,time
import pandas as pd,numpy as np,xarray as xr
part=int(sys.argv[1])
s=pd.read_csv('ranges.csv')
cols=sorted({(int((y+90)*4)+i,int(x*4)+j) for x,y in zip(s.x,s.y) for i in range(-2,4) for j in range(-3,5)})
ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1',chunks=None,storage_options={'token':'anon'})
a,b=np.array(cols).T
iy=np.array([np.argmin(abs(ds.latitude.values-y)) for y in a/4-90])
ix=np.array([np.argmin(abs(ds.longitude.values-x)) for x in b/4])
times=[pd.Timestamp(year=y,month=m,day=1+((7*m+11*y)%27+14)%28,hour=9) for y in [2017,2018,2019,2020,2021,2022,2025] for m in range(1,13)]
def get(t,name):
 for retry in range(5):
  try:
   x=ds[name].sel(time=t,hybrid=slice(88,137)).transpose('hybrid','latitude','longitude').values
   v=x[:,iy,ix].copy()
   assert v.shape==(50,len(cols)) and np.isfinite(v).all()
   return v
  except Exception as e:
   print(str(e)[:150])
   if retry==4:raise
   time.sleep(2**retry)
for i in range(part,len(times),14):
 t=times[i]
 obs=[]
 for lag in range(-2,3):
  h=t+pd.Timedelta(hours=lag)
  obs.append([get(h,'geopotential')/9.80665,get(h,'fraction_of_cloud_cover')])
  print(i,h,flush=True)
 met=[get(t,n) for n in ['temperature','specific_humidity','u_component_of_wind','v_component_of_wind']]
 np.savez_compressed('cap%03d.npz'%i,obs=obs,met=met,cols=cols,time=str(t))
