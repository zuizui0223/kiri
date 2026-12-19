import numpy as np,pandas as pd,glob,os
from pathlib import Path
os.makedirs('out',exist_ok=True)
if Path('results/hok_features.csv').exists():
 d=pd.read_csv('results/hok_features.csv')
else:
 from global_land_mask import globe
 import rasterio as rio
 d=pd.read_csv('pilot/matched.csv',parse_dates=['utc'])
 d=d[d.fog.notna()][['station','utc','fog','lat','lon','offset_km','dem','base','top','grid_z','cover','qf']].reset_index(drop=True)
 assert not d.duplicated(['station','utc']).any()
 print('reports',len(d),d.fog.sum())
 tiles={}
 def terrain(x,y):
  z=np.zeros(x.shape)
  for i,j in set(zip(np.floor(x).astype(int),np.floor(y).astype(int))):
   take=(np.floor(x)==i)&(np.floor(y)==j)
   if (i,j) not in tiles:
    name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
    import requests
    url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
    for k in range(4):
     r=requests.get(url,timeout=45)
     if r.ok or r.status_code==404:break
    if r.status_code==404:tiles[i,j]=None
    else:
     r.raise_for_status()
     with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
   if tiles[i,j] is not None:
    a,tr=tiles[i,j];z[take]=a[tuple(rio.transform.rowcol(tr,x[take],y[take]))]
  return z
 for t,g in d.groupby('utc'):
  with np.load(t.strftime('env/%Y%m%d%H.npz')) as p:
   v=p['data'][:,np.abs(p['y'][:,None]-g.lat.values).argmin(0),np.abs(p['x'][:,None]-g.lon.values).argmin(0)]
   d.loc[g.index,['T','Td','u','v','blh','ps','lcc','T975','gp']]=v.T
 for station,g in d.groupby('station'):
  b=g.iloc[0];x,y=b.lon,b.lat
  speed=np.hypot(g.u,g.v).values
  theta=np.arange(16)*np.pi/8
  along=np.arange(1,81)
  dx=1/(111*np.cos(np.radians(y)));dy=1/111
  X=x-np.outer(g.u.values/np.maximum(speed,.01),along)*dx
  Y=y-np.outer(g.v.values/np.maximum(speed,.01),along)*dy
  d.loc[g.index,'sea']=globe.is_ocean(Y,X).mean(axis=1)
  zz=terrain(np.array([x]),np.array([y]))[0]
  ring=terrain(x+np.cos(theta)*3*dx,y+np.sin(theta)*3*dy)
  upstream=terrain(X[:,:5].ravel(),Y[:,:5].ravel()).reshape(len(g),5)
  d.loc[g.index,'z']=zz
  d.loc[g.index,'bowl']=np.median(ring)-zz
  d.loc[g.index,'rise']=zz-upstream.mean(axis=1)

 d.to_csv('out/features.csv',index=False)
