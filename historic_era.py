from pathlib import Path
Path('out').mkdir(exist_ok=True)
"""ERA5 fraction profiles for remaining hours of 2024. No species information."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
part=int(sys.argv[1])
t=pd.read_csv('results/mount_archive/common_jst.csv',parse_dates=['t']).t
assert len(t)==t.nunique()==1769 and set(t.dt.hour)=={9,15}
times=(t-pd.Timedelta(hours=9)).to_numpy(dtype='datetime64[ns]')[part::16]
sites=np.array([[35.417,136.417,1377],[33.85,134.1,1946],[32.8833333,131.0666666,1144.4],[36.7333333,139.5,1294]])
offsets=np.array([[0,0],[0,1],[1,0],[1,1]])
corners=(np.floor(sites[:,None,:2]*4)+offsets)/4
lat,lon=corners.reshape(-1,2).T
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
levels=np.arange(109,138)
print(len(times),times[[0,-1]],ds.time.values[-1],flush=True)
def fetch(t):
 for trial in range(5):
  try:
   def get(v):
    a=ds[v].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
    return a[:,iy,ix].T.reshape(4,4,-1).copy()
   h=get('geopotential')/9.80665
   f=get('fraction_of_cloud_cover')
   assert np.isfinite(h).all() and np.all(np.diff(h,axis=-1)<0) and f.min()>=-.0001 and f.max()<=1.0001
   return np.stack([h,np.clip(f,0,1)]).astype('f4')
  except Exception as e:
   print(t,str(e)[:250],flush=True)
   if trial==4:raise
   time.sleep(3*(trial+1))
with ThreadPoolExecutor(4) as pool:
 data=[]
 for x in pool.map(fetch,times):
  data.append(x)
  if len(data)%20==0:print(len(data),flush=True)
np.savez_compressed(f'out/hist{part}.npz',t=times,data=np.stack(data),lat=lat,lon=lon,levels=levels,sites=sites,corners=corners)

