import numpy as np,pandas as pd,rasterio as rio,requests,os
from global_land_mask import globe
os.makedirs('out',exist_ok=True)
d=pd.read_csv('input/annual24.csv.gz').groupby('station')[['lon','lat']].median().reset_index()
theta=np.arange(0,360,5)*np.pi/180
pts=[]
for b in d.itertuples():
 x,y=b.lon,b.lat
 dx=1/(111*np.cos(np.radians(y)));dy=1/111
 X=x-np.outer(np.cos(theta),np.arange(1,51)/10)*dx
 Y=y-np.outer(np.sin(theta),np.arange(1,51)/10)*dy
 pts.append(pd.DataFrame(dict(station=b.station,x=np.r_[x,X.ravel()],y=np.r_[y,Y.ravel()])))
a=pd.concat(pts,ignore_index=True)
def sample(item):
 (i,j),b=item
 name=f'Copernicus_DSM_COG_10_N{j:02}_00_E{i:03}_00_DEM'
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 for k in range(4):
  try:
   r=requests.get(url,timeout=45)
   if r.status_code==404:
    assert globe.is_ocean(b.y.values,b.x.values).all()
    return pd.Series(0.,index=b.index)
   r.raise_for_status()
   with rio.MemoryFile(r.content) as m,m.open() as ds:
    iy,ix=rio.transform.rowcol(ds.transform,b.x.values,b.y.values)
    z=ds.read(1)[np.clip(iy,0,ds.height-1),np.clip(ix,0,ds.width-1)]
    return pd.Series(z,index=b.index)
  except Exception:
   if k==3:raise
import concurrent.futures as cf
with cf.ThreadPoolExecutor(5) as p:
 a['z']=pd.concat(p.map(sample,a.groupby([np.floor(a.x).astype(int),np.floor(a.y).astype(int)])))
assert a.z.between(-100,4000).all()
rows=[]
for key,g in a.groupby('station'):
 z=g.z.values
 h=z[1:].reshape(len(theta),50)
 path=np.c_[h[:,::-1],np.repeat(z[0],len(theta))]
 climb=np.maximum(0,np.diff(path,axis=1)).sum(axis=1)
 rows.append(pd.DataFrame(dict(station=key,angle30=np.arange(0,360,5),h30=z[0],net=z[0]-h[:,9::10].mean(axis=1),climb=climb,ridge=path.max(axis=1)-z[0])))
pd.concat(rows).to_csv('out/paths.csv',index=False)
print(len(rows))
