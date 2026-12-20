from pathlib import Path
import sys,time,concurrent.futures as cf
import numpy as np,pandas as pd,xarray as xr
m=int(sys.argv[1])
r=pd.read_csv('in/baseline.csv',dtype={'key':str}).dropna(subset=['cif_day']).reset_index(drop=True)
assert r.key.is_unique
def open_ds(path):
 return xr.open_zarr('gs://gcp-public-data-arco-era5/ar/'+path,chunks=None,storage_options={'token':'anon'})
ds=open_ds('full_37-1h-0p25deg-chunk-1.zarr-v3')

ml=open_ds('model-level-1h-0p25deg.zarr-v1')
def corners(d):
 y=d.latitude.values;x=d.longitude.values
 a=np.floor(r.y.values*4)/4;b=np.floor(r.x.values*4)/4
 Y=np.array([a,a,a+.25,a+.25]);X=np.array([b,b+.25,b,b+.25])
 w=(1-4*np.abs(Y-r.y.values))*(1-4*np.abs(X-r.x.values))
 assert np.allclose(w.sum(0),1)
 return abs(y[:,None,None]-Y).argmin(0),abs(x[:,None,None]-(X%360)).argmin(0),w
i,j,w=corners(ds)
u,v,_=corners(ml)
def read(t):
 for k in range(5):
  try:
   def surface(name):
    a=ds[name].sel(time=t).transpose('latitude','longitude').values[i,j]
    return (a*w).sum(0)
   H=ml['geopotential'].sel(time=t,hybrid=137).transpose('latitude','longitude').values/9.80665-10
   h=(H[u,v]*w).sum(0)
   A=ds['2m_temperature'].sel(time=t).transpose('latitude','longitude').values
   def at(di,dj):
    return ((A[i+di,j+dj]+.0065*H[u+di*np.sign(np.diff(ds.latitude.values)[0]*np.diff(ml.latitude.values)[0]).astype(int),v+dj])*w).sum(0)
   grad=np.hypot((at(2,0)-at(-2,0))/1.11,(at(0,2)-at(0,-2))/(1.11*np.cos(np.radians(r.y))))
   out=pd.DataFrame(dict(key=r.key,t=t,T=surface('2m_temperature'),D=surface('2m_dewpoint_temperature'),U=surface('10m_u_component_of_wind'),V=surface('10m_v_component_of_wind'),h=h,grad=grad,lcc=surface('low_cloud_cover')))
   assert out.notna().all().all()
   return out
  except Exception as e:
   print(repr(e)[:200])
   if k==4:raise
   time.sleep(k+1)
times=[pd.Timestamp(y,m,d,h) for y,d in [(2016,5),(2020,15)] for h in range(24)]
with cf.ThreadPoolExecutor(5) as pool:a=pd.concat(pool.map(read,times))
print(a.describe())
Path('out').mkdir(exist_ok=True)
a.to_csv('out/env%d.csv.gz'%m,index=False)
