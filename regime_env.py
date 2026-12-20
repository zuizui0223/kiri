from pathlib import Path
import sys,time,concurrent.futures as cf
import numpy as np,pandas as pd,xarray as xr
m=int(sys.argv[1])
r=pd.read_csv('in/baseline.csv',dtype={'key':str})
old=pd.concat([pd.read_csv(p,dtype={'key':str}) for k in ['rank','persist'] for p in Path('results').glob(k+'_points_*.csv')])
r=pd.concat([r,old[old.period=='day'],pd.read_csv('results/spread_sites.csv',dtype={'key':str})],ignore_index=True)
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
i,j,w=corners(ds);u,v,_=corners(ml)
print('FIELDS',[k for k in ds if 'cloud' in k])
def read(t):
 for k in range(5):
  try:
   def surface(name):
    a=ds[name].sel(time=t).transpose('latitude','longitude').values[i,j]
    return (a*w).sum(0)
   def profile(name,lev):
    a=ml[name].sel(time=t,hybrid=lev).transpose('latitude','longitude').values[u,v]
    return (a*w).sum(0)
   out=pd.DataFrame(dict(U=surface('10m_u_component_of_wind'),V=surface('10m_v_component_of_wind'),upper=profile('temperature',130),lcc=surface('low_cloud_cover'),key=r.key,t=t,T=surface('2m_temperature'),D=surface('2m_dewpoint_temperature'),h=profile('geopotential',137)/9.80665-10))
   assert out.notna().all().all()
   a=ds['cloud_base_height'].sel(time=t).transpose('latitude','longitude').values[i,j]
   ok=np.isfinite(a)&(a>=0)&(a<20000)
   ww=(ok*w).sum(0)
   out['cbh']=np.where(ww>.49,(np.where(ok,a,0)*w).sum(0)/np.maximum(ww,.001),np.nan)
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
