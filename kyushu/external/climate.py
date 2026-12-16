import sys,requests,numpy as np,xarray as xr
name=sys.argv[1]
for host in ['climate.northwestknowledge.net','thredds.northwestknowledge.net','tds-proxy.nkn.uidaho.edu']:
 for route in ['ncss/grid','ncss']:
  try:
   u=f'https://{host}/thredds/{route}/agg_terraclimate_{name}_1950_CurrentYear_GLOBE.nc'
   r=requests.get(u,params=dict(var=name,north=34.8,south=32.4,west=131.8,east=137.2,time_start='1991-01-01T00:00:00Z',time_end='2020-12-31T23:59:59Z',accept='netcdf'),timeout=60)
   print(r.status_code,r.url,len(r.content),r.content[:120],flush=True)
   r.raise_for_status()
   open(name+'.nc','wb').write(r.content)
   a=xr.open_dataset(name+'.nc')
   print(a,a.attrs,a[name].attrs,flush=True)
   assert len(a.time)==360
   np.savez_compressed(name+'.npz',time=a.time.values,lat=a.lat.values,lon=a.lon.values,x=a[name].transpose('time','lat','lon').values,units=a[name].units,source=r.url)
   sys.exit(0)
  except Exception as e:print(str(e)[:300],flush=True)
raise RuntimeError('subset failed')
