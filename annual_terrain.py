import numpy as np,pandas as pd,rasterio as rio,requests,os
from global_land_mask import globe
os.makedirs('out',exist_ok=True)
d=pd.read_csv('in/obs.csv.gz',parse_dates=['utc'])
d=d[d.utc.dt.hour.isin([0,6,12,18])]
d=d.groupby('station')[['lon','lat']].median().reset_index()
theta=np.arange(360)*np.pi/180
ring=np.arange(16)*np.pi/8
pts=[]
for b in d.itertuples():
 x,y=b.lon,b.lat
 dx=1/(111*np.cos(np.radians(y)));dy=1/111
 X=x-np.outer(np.cos(theta),np.arange(1,81))*dx
 Y=y-np.outer(np.sin(theta),np.arange(1,81))*dy
 sea=globe.is_ocean(Y,X).mean(axis=1)
 xx=np.r_[x,x+np.cos(ring)*3*dx,X[:,:5].ravel()]
 yy=np.r_[y,y+np.sin(ring)*3*dy,Y[:,:5].ravel()]
 pts.append(pd.DataFrame(dict(station=b.station,x=xx,y=yy)))
 np.save('out/'+b.station+'.npy',sea)
a=pd.concat(pts,ignore_index=True)
def sample(item):
 (i,j),b=item
 name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
 url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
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
 rows.append(pd.DataFrame(dict(station=key,angle=np.arange(360),z=z[0],bowl=np.median(z[1:17])-z[0],rise=z[0]-z[17:].reshape(360,5).mean(axis=1),sea=np.load('out/'+key+'.npy'))))
 os.remove('out/'+key+'.npy')
pd.concat(rows).to_csv('out/terrain.csv.gz',index=False)
print(len(rows))
