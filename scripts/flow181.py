import xarray as xr,numpy as np,pandas as pd,requests,time
from pathlib import Path
from rasterio.io import MemoryFile
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
st=pd.read_csv('st/stations.csv',dtype={'sid':str})
import sys
ap=pd.read_csv("wx/sites.csv").rename(columns={"station":"sid"})
st=pd.concat([st[st.country=="JP"],ap],ignore_index=True)
assert not st.sid.duplicated().any()
ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={'token':'anon'})
vars=['specific_cloud_liquid_water_content','specific_humidity','geopotential','temperature','u_component_of_wind','v_component_of_wind']
print([(v,ds[v].dims,ds[v].encoding.get('chunks')) for v in vars if v in ds])
print([k for k in ds if 'cloud' in k or 'humidity' in k])
print(ds.level.values)
ix=[np.abs(ds.latitude.values-lat).argmin() for lat in st.lat]
jx=[np.abs(ds.longitude.values-lon).argmin() for lon in st.lon]
ix=np.array(ix);jx=np.array(jx)
def get(v,t):
 for i in range(5):
  try:
   x=ds[v].sel(time=t)
   return (x.transpose('level','latitude','longitude') if 'level' in x.dims else x.transpose('latitude','longitude')).values
  except Exception:
   if i==4:raise
   time.sleep(5)
def slot(t):
 print(t,flush=True)
 u,v,T,Td=[get(k,t)[ix,jx] for k in ('10m_u_component_of_wind','10m_v_component_of_wind','2m_temperature','2m_dewpoint_temperature')]
 lag=t-np.timedelta64(3,'h')
 old=get('2m_temperature',lag)[ix,jx]
 w=np.hypot(u,v)
 angle=np.arctan2(v,u/np.cos(np.radians(st.lat.values)))
 i=ix+np.rint(np.sin(angle)).astype(int)
 j=jx-np.rint(np.cos(angle)).astype(int)
 terrain=get('geopotential_at_surface',t)/9.80665
 zup=terrain[i,j]
 surround=np.stack([terrain[ix+l,jx+m] for l in [-1,0,1] for m in [-1,0,1] if l or m])
 z=get('geopotential',lag)[:,i,j]/9.80665
 q=get('specific_cloud_liquid_water_content',lag)[:,i,j]
 valid=(z>=zup-5)&(z<=zup+1000)
 assert valid.any(0).all()
 cloud=np.where(valid,q,0).max(0)
 return pd.DataFrame(dict(sid=st.sid.values,t=t,speed=w,temp=T,dew=Td,prev=old,upz=zup,ring=surround.mean(0),upcloud=cloud))
idx=int(sys.argv[1])
times=[np.datetime64(f'{p}-{d:02}T{hour:02}:00:00')-np.timedelta64(9,'h') for p in pd.period_range('2023-08','2025-10',freq='M') if 5<=p.month<=10 for d in (3,10,17,24) for hour in (6,9,12,15)]
a=pd.concat([slot(t) for t in times[idx::16]],ignore_index=True)
assert a.notna().all().all()
a.to_csv(out/f'flow{idx}.csv.gz',index=False)
