from pathlib import Path
Path('out').mkdir(exist_ok=True)
"""ERA5 fraction profiles for 2010 German mountain transfer."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
part=int(sys.argv[1])
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]

p=pd.concat([pd.read_csv('layer/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
a=pd.DataFrame([s.split()[:6]+[s[60:102].strip()] for s in open('pool/VV.txt',encoding='latin1').readlines()[2:]],columns='key start end z y x name'.split())
for k in 'z y x'.split():a[k]=a[k].astype(float)
a['sep']=12742*np.arcsin(cKDTree(xyz(p)).query(xyz(a))[0]/2)
d=a[(a.sep>10)&(a.z>=300)&(a.start<='20100101')&(a.end>='20101231')].copy()

sites=d[['y','x','z']].values
times=pd.date_range('2010-01-01','2011-01-01',freq='h',inclusive='left')
times=times[times.hour.isin([4,5,6,10,11,12])].to_numpy(dtype='datetime64[ns]')[part::20]
offsets=np.array([[0,0],[0,1],[1,0],[1,1]])
corners=(np.floor(sites[:,None,:2]*4)+offsets)/4
lat,lon=corners.reshape(-1,2).T
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
sl=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
sy=np.array([np.where(sl.latitude.values==v)[0].item() for v in lat])
sx=np.array([np.where(sl.longitude.values==v)[0].item() for v in lon])
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
levels=np.arange(109,138)
print(len(times),times[[0,-1]],ds.time.values[-1],flush=True)
def fetch(t):
 for trial in range(5):
  try:
   def get(v):
    a=ds[v].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
    return a[:,iy,ix].T.reshape(len(d),4,-1).copy()
   h=get('geopotential')/9.80665
   full=pd.Timestamp(t).hour in [6,12]
   f=get('fraction_of_cloud_cover') if full else np.zeros_like(h)
   u=get('u_component_of_wind') if full else np.zeros_like(h)
   v=get('v_component_of_wind') if full else np.zeros_like(h)
   temp=get('temperature')
   q=get('specific_humidity')
   assert np.isfinite(h).all() and np.all(np.diff(h,axis=-1)<0) and f.min()>=-.0001 and f.max()<=1.0001
   m=sl.mean_sea_level_pressure.sel(time=t).transpose('latitude','longitude').values[sy,sx].reshape(len(d),4,1)
   assert m.min()>85000 and m.max()<110000
   return np.stack([h,np.clip(f,0,1),u,v,temp,q,np.broadcast_to(m,h.shape)]).astype('f4')
  except Exception as e:
   print(t,str(e)[:250],flush=True)
   if trial==4:raise
   time.sleep(3*(trial+1))
with ThreadPoolExecutor(3) as pool:
 data=[]
 for x in pool.map(fetch,times):
  data.append(x)
  if len(data)%20==0:print(len(data),flush=True)
np.savez_compressed(f'out/oro{part}.npz',t=times,data=np.stack(data),lat=lat,lon=lon,levels=levels,sites=sites,corners=corners)

