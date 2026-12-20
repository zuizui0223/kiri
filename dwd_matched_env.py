from pathlib import Path
import sys,time,concurrent.futures as cf
import numpy as np,pandas as pd,xarray as xr
m=int(sys.argv[1])
r=pd.read_csv('in/baseline.csv',dtype={'key':str})
year=int(r.yr.iloc[0]) if sys.argv[2]=='auto' else int(sys.argv[2])
r=r[r.yr==year].reset_index(drop=True)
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

def read(t):
 for k in range(4):
  try:
   def field(name):
    a=ds[name].sel(time=t).transpose('latitude','longitude').values[i,j]
    return (a*w).sum(0)
   def prof(name):
    a=ml[name].sel(time=t,hybrid=slice(91,137)).transpose('hybrid','latitude','longitude').values
    return (a[:,u,v]*w).sum(axis=1)[::-1].T
   z=prof('geopotential')/9.80665
   c=prof('fraction_of_cloud_cover')
   assert z.shape==(len(r),47) and np.isfinite(z).all() and (np.diff(z,axis=1)>0).all() and np.isfinite(c).all(),(t,z.shape,np.nanmean(z),np.nanmean(c))
   temperature=prof('temperature')
   surface=field('2m_temperature')
   # Overnight cooling from 6 h prior and low-level temperature inversion.
   previous=ds['2m_temperature'].sel(time=t-pd.Timedelta(hours=6)).transpose('latitude','longitude').values[i,j]
   cooling=(previous*w).sum(0)-surface
   inversion=np.max(np.where(z-z[:,0,None]<=1000,temperature-temperature[:,0,None],-np.inf),axis=1)
   return z,c,cooling,inversion,field('10m_u_component_of_wind'),field('10m_v_component_of_wind')
  except Exception as e:
   print('RETRY',t,repr(e)[:180])
   if k==3:raise
   time.sleep(2+k)
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
la,lo=np.radians(r.y.values),np.radians(r.x.values)
dist=12742*np.arcsin(np.sqrt(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2))
labels=fcluster(linkage(squareform(dist,checks=False),method='complete'),125,criterion='distance')
hours=pd.read_csv('in/hours.csv.gz',dtype={'id':str},parse_dates=['t'])
chosen=set()
for label,g in r.groupby(labels):
 if len(g)<3:continue
 common=hours[(hours.id.isin(g.key))&(hours.t.dt.month==m)].groupby('t').id.nunique()
 common=common[common==len(g)].index.sort_values()
 if len(common):
  chosen.update(common[np.linspace(0,len(common)-1,min(18,len(common))).round().astype(int)])
times=sorted(chosen)
print('SELECTED_TIMES',m,len(times),flush=True)
if not times:raise RuntimeError('No common times')
with cf.ThreadPoolExecutor(2) as ex:vals=list(ex.map(read,times))
columns=['z','c','cooling','inversion','u','v']
arrays={name:np.array(values,dtype='float32') for name,values in zip(columns,zip(*vals))}
Path('out').mkdir(exist_ok=True)
np.savez_compressed('out/prof%d.npz'%m,**arrays,t=np.array(times,dtype='datetime64[h]'),key=np.array(r.key.tolist(),dtype='U'))
