import shapely.geometry
import requests,io,zipfile,hashlib,shapefile,shapely
import pandas as pd,numpy as np
from pyproj import Geod
from pathlib import Path
url='https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_ocean.zip'
res=requests.get(url,timeout=90);res.raise_for_status()
out=Path('flow_out');out.mkdir(exist_ok=True)
(out/'source.txt').write_text(url+' '+hashlib.sha256(res.content).hexdigest())
z=zipfile.ZipFile(io.BytesIO(res.content))
f=shapefile.Reader(**{k:io.BytesIO(z.read('ne_10m_ocean.'+k)) for k in ('shp','shx','dbf')})
ocean=[shapely.geometry.shape(s.__geo_interface__) for s in f.shapes()]
for g in ocean:shapely.prepare(g)
from scripts.ground_core import bilinear_corners
geod=Geod(ellps='WGS84')
sites=pd.read_csv('lag/wet_sites.csv',dtype={'STATION':str})
ang=np.repeat(np.arange(0.,360,5),60)
dist=np.tile(np.arange(2500.,300000.,5000),72)
def mask(r):
 x,y,_=geod.fwd(np.full(len(ang),r.lon),np.full(len(ang),r.lat),ang,dist)
 return np.logical_or.reduce([shapely.contains_xy(g,x,y) for g in ocean]).reshape(72,60)
events=[]
for panel,b in sites.groupby('panel'):
 root=Path(panel)
 ids,w=bilinear_corners(b.lon,b.lat)
 lines=np.stack([np.load(root/(k+'.npy')) for k in b.STATION])
 water=np.stack([mask(r) for r in b.itertuples()])
 I=np.arange(len(b))[:,None]
 files=sorted(root.glob('p*.npz'))
 assert len(files)==96
 for f in files:
  with np.load(f) as ar:
   ix=np.searchsorted(ar['ids'],ids)
   assert np.array_equal(ar['ids'][ix],ids)
   h=(ar['h'][-23:,ix]*w).sum(1).T[:,::-1]
   T,q,u,v=(ar['v'][:,:,ix]*w).sum(2).transpose(0,2,1)[:,:,::-1]
  def layer(x):
   return np.array([np.interp(np.arange(100,601,100),z-z[0]+10,y) for z,y in zip(h,x)])
  U,V,Q=map(layer,(u,v,q))
  sp=np.hypot(U.mean(1),V.mean(1))
  az=np.rint(np.degrees(np.arctan2(-V.mean(1),-U.mean(1)))/5).astype(int)
  ray=(az[:,None]+np.arange(-3,4))%72
  slope=(b.dem.values-lines[I,ray].mean(1))/3000
  p=b[['STATION','region']].copy()
  p['time']=int(f.stem[1:]);p['speed']=sp;p['lift']=np.maximum(0,slope)*sp
  p['flux']=1000*np.hypot((Q*U).mean(1),(Q*V).mean(1))
  for name,offset in [('up',0),('reverse',36)]:
   points=water[I,(18-ray+offset)%72].mean(1)
   for radius in [75,150,300]:
    p[name+str(radius)]=points[:,:radius//5].sum(1)*5
  events.append(p)
a=pd.concat(events,ignore_index=True)
inv=pd.read_csv('inv/layers.csv.gz',dtype={'STATION':str})
a=a.merge(inv,on=['STATION','time'],validate='1:1')
assert len(a)==113*96 and np.isfinite(a.select_dtypes('number')).all().all()
a.to_csv(out/'events.csv.gz',index=False)
print(a.groupby('region')[['up150','reverse150','flux','lift']].mean())
