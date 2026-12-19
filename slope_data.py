import pandas as pd,numpy as np,sys
r=pd.read_csv('results/thermal_sites.csv',dtype={'key':str}).query("period=='all'")
if sys.argv[1]=='wind':
 import xarray as xr,time,concurrent.futures as cf
 d=pd.read_csv('ref/events.csv.gz',parse_dates=['utc'],dtype={'key':str})
 d=d[(d.flag=='ok')&(d.w>0)]
 ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
 def get(item):
  t,g=item
  for i in range(5):
   try:
    u,v=[ds['10m_'+k+'_component_of_wind'].sel(time=t).transpose('latitude','longitude').values for k in ['u','v']]
    rows=[]
    for j,b in g.iterrows():
     y=int(np.argmin(abs(ds.latitude.values-b.y)));x=int(np.argmin(abs(ds.longitude.values-b.x%360)))
     rows.append([j,u[y,x],v[y,x]])
    return rows
   except Exception as e:
    print(str(e)[:180])
    if i==4:raise
    time.sleep(2)
 with cf.ThreadPoolExecutor(8) as p:
  a=[row for rows in p.map(get,d.groupby('utc')) for row in rows]
 pd.DataFrame(a,columns=['i','u','v']).to_csv('wind.csv',index=False)
 print(len(a))
else:
 import rasterio as rio,requests,concurrent.futures as cf,time
 points=[]
 for b in r.itertuples():
  x,y=np.meshgrid(round(4*b.x)/4+np.arange(-5,6)/44,round(4*b.y)/4+np.arange(-5,6)/44)
  for j,(lon,lat) in enumerate(zip(np.r_[b.x,x.ravel()],np.r_[b.y,y.ravel()])):
   for k,(dx,dy) in enumerate([(0,0),(300,0),(-300,0),(0,300),(0,-300)]):
    points.append([b.key,j,k,lon+dx/111200/np.cos(np.radians(lat)),lat+dy/111200])
 a=pd.DataFrame(points,columns=['key','j','k','x','y'])
 def tile(item):
  (x,y),g=item
  for res in [30,90]:
   name=f'Copernicus_DSM_COG_{res//3:02d}_N{int(y):02d}_00_E{int(x):03d}_00_DEM'
   for retry in range(3):
    try:
     q=requests.get(f'https://copernicus-dem-{res}m.s3.amazonaws.com/{name}/{name}.tif',timeout=45)
     if q.status_code==404:break
     q.raise_for_status()
     with rio.MemoryFile(q.content) as mem,mem.open() as z:
      g=g.copy()
      g['z']=[s[0] for s in z.sample(zip(g.x,g.y))]
      g['res']=res
      return g
    except Exception as e:print(name,str(e)[:120]);time.sleep(1)
  raise RuntimeError((x,y))
 with cf.ThreadPoolExecutor(6) as p:
  out=pd.concat(p.map(tile,a.groupby([np.floor(a.x),np.floor(a.y)])))
 print(out.res.value_counts(),out.z.describe())
 out.to_csv('dem.csv',index=False)
