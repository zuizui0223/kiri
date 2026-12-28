import xarray as xr,numpy as np,pandas as pd,requests,time
from pathlib import Path
from rasterio.io import MemoryFile
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
st=pd.read_csv('st/stations.csv',dtype={'sid':str})
def sample(s):
 i,j=int(s.lat),int(s.lon)
 k=f'Copernicus_DSM_COG_30_N{i:02}_00_E{j:03}_00_DEM'
 r=requests.get(f'https://copernicus-dem-90m.s3.amazonaws.com/{k}/{k}.tif',timeout=90)
 r.raise_for_status()
 with MemoryFile(r.content) as f,f.open() as ds:
  u,v=ds.index(s.lon,s.lat)
  d=ds.read(1,window=((u-1,u+2),(v-1,v+2)))
 return [s.sid,d[1,1],np.median(d)]
with ThreadPoolExecutor(4) as pool:
 dem=pd.DataFrame(pool.map(sample,st.itertuples()),columns=['sid','dem','median'])
import sys
if sys.argv[1]=='0':dem.to_csv(out/'dem.csv',index=False)
print((dem.dem-st.elev).describe())
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={'token':'anon'})
vars=['specific_cloud_liquid_water_content','specific_humidity','geopotential','temperature','u_component_of_wind','v_component_of_wind']
print([(v,ds[v].dims,ds[v].encoding.get('chunks')) for v in vars if v in ds])
print([k for k in ds if 'cloud' in k or 'humidity' in k])
print(ds.level.values)
ix=[np.abs(ds.latitude.values-lat).argmin() for lat in st.lat]
jx=[np.abs(ds.longitude.values-lon).argmin() for lon in st.lon]
def slot(t):
 a={}
 for v in vars[:4]:
  t0=time.time()
  for trial in range(4):
   try:
    b=ds[v].sel(time=np.datetime64(t)).transpose('level','latitude','longitude').values
    break
   except Exception:
    if trial==3:raise
    time.sleep(4)
  a[v]=b[:,ix,jx].T.ravel()
  print(t,v,time.time()-t0,flush=True)
 a=pd.DataFrame(a);a['sid']=np.repeat(st.sid.values,len(ds.level));a['level']=np.tile(ds.level.values,len(st));a['t']=t
 return a[a.level>=500]
import sys
idx=int(sys.argv[1])
times=[f'{p}-{d:02}T{hour:02}:00:00' for p in pd.period_range('2023-08','2025-12',freq='M') for d,hour in [(3,0),(17,6)]]
a=pd.concat([slot(t) for t in times[idx::8]],ignore_index=True)
T=a.temperature-273.15
q=a.specific_humidity
a['rh']=100*a.level*q/(.622+.378*q)/(6.112*np.exp(17.67*T/(T+243.5)))
a['z']=a.geopotential/9.80665
assert a.rh.notna().all() and a.z.notna().all()
a.to_csv(out/f'profile{idx}.csv',index=False)
