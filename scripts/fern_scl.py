"""Extract overpass SCL at original 20 m pixels and a fixed reference lattice."""
import numpy as np,pandas as pd,rasterio as rio,sys,time,requests
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer
tile=sys.argv[1]
d=pd.read_csv('scenes.csv')
d=d[d.tile==tile].copy()
p=pd.read_csv('points.csv.gz')
p=p[(p.z>=200)&(p.region=='Kyushu')&p.annual.notna()]
with rio.open('Kyushu_20m.tif') as a:
 xy=Transformer.from_crs(4326,a.crs,always_xy=True).transform(p.x.values,p.y.values)
 i,j=rio.transform.rowcol(a.transform,*xy)
 views=a.read(2)
 u,v=np.where(views[7::15,7::15]>0)
 keys=np.unique(np.r_[i*15000+j,(u*15+7)*15000+v*15+7])
 r,c=keys//15000,keys%15000
 n=views[r,c]
 x=498010+20*c;y=3769990-20*r
 del views
def read(url):
 for attempt in range(6):
  try:
   resp=requests.get(url,timeout=60)
   resp.raise_for_status()
   with rio.MemoryFile(resp.content) as m,m.open() as a:
    return a.read(1),a.transform,a.crs
  except Exception as e:
   if attempt==5:raise
   time.sleep(2*(attempt+1))
src,tr,crs=read(d.scl.iloc[0])
xy=Transformer.from_crs(32652,crs,always_xy=True).transform(x,y)
i,j=rio.transform.rowcol(tr,*xy)
k=(i>=0)&(i<src.shape[0])&(j>=0)&(j<src.shape[1])&(n>0)
i,j=i[k],j[k]
print(tile,len(i),len(d),flush=True)
def extract(url):
 a,t,b=read(url)
 assert t==tr and b==crs
 return a[i,j]
if len(i):
 with ThreadPoolExecutor(10) as pool:
  vals=[]
  for v in pool.map(extract,d.scl):
   vals.append(v)
   if len(vals)%100==0:print(len(vals),flush=True)
 scl=np.stack(vals)
 count=((scl>=2)&(scl<=11)).sum(0)
 chosen=(count==n[k])&((scl==11).sum(0)/np.maximum(count,1)<.05)
 times=pd.to_datetime(d.datetime,utc=True,format='ISO8601').dt.round('h').dt.tz_localize(None).to_numpy('datetime64[h]')
 print('matched',chosen.sum())
 np.savez_compressed(tile+'.npz',key=keys[k][chosen],scl=scl[:,chosen],t=times)
else:np.savez_compressed(tile+'.npz',key=np.array([],int))
