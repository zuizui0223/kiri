from pathlib import Path
Path('out').mkdir(exist_ok=True)
"""ERA5 model levels for fixed 09 and 15 JST slots. No species information."""
import numpy as np,pandas as pd,xarray as xr,sys,time
from concurrent.futures import ThreadPoolExecutor
URI="gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1"
year,part=map(int,sys.argv[1:])
times=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',inclusive='left',freq='h')
times=times[times.hour.isin([0,6])].to_numpy('datetime64[h]')[part::8]
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
lat=np.arange(29,35.01,.25);lon=np.arange(128,133.01,.25)
iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
levels=np.arange(100,138)
surface=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={'token':'anon'})
print([k for k in surface.data_vars if any(key in k for key in ['stress','friction','radiation','dissipation'])])
sy=np.array([np.where(surface.latitude.values==v)[0].item() for v in lat])
sx=np.array([np.where(surface.longitude.values==v)[0].item() for v in lon])
fields=['surface_net_thermal_radiation','surface_net_solar_radiation','2m_temperature','2m_dewpoint_temperature']
extra=next(([k] for k in ['friction_velocity','instantaneous_turbulent_surface_stress','instantaneous_10m_wind_gust'] if k in surface),[])
fields+=extra
print([(k,surface[k].attrs.get("units")) for k in fields])
print(len(times),times[[0,-1]],ds.time.values[-1],flush=True)
def fetch(t):
 for trial in range(5):
  try:
   def get(v,timepoint):
    a=ds[v].sel(time=timepoint,hybrid=levels).transpose('hybrid','latitude','longitude').values
    return a[:,iy[:,None],ix].transpose(1,2,0).copy()
   prev=t-np.timedelta64(1,'h')
   key='specific_cloud_liquid_water_content'
   cloud=np.stack([get(key,t),get(key,prev),get("geopotential",prev)/9.80665])
   weather=np.stack([surface[k].sel(time=prev if k.startswith('2m_') else t).transpose("latitude","longitude").values[np.ix_(sy,sx)] for k in fields])
   assert np.isfinite(cloud).all() and np.isfinite(weather).all()
   return cloud.astype('f4'),weather.astype('f4')
  except Exception as e:
   print(t,str(e)[:250],flush=True)
   if trial==4:raise
   time.sleep(3*(trial+1))
with ThreadPoolExecutor(3) as pool:
 data=[]
 for x in pool.map(fetch,times):
  data.append(x)
  if len(data)%20==0:print(len(data),flush=True)
np.savez_compressed(f'out/water{year}_{part}.npz',t=times,cloud=np.stack([v[0] for v in data]),weather=np.stack([v[1] for v in data]),fields=fields,lat=lat,lon=lon,levels=levels)

