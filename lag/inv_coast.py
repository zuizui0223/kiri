import shapely.geometry
import requests,io,zipfile,hashlib,shapefile,shapely
import pandas as pd,numpy as np
from pyproj import Geod
from pathlib import Path
url='https://naturalearth.s3.amazonaws.com/10m_physical/ne_10m_ocean.zip'
res=requests.get(url,timeout=90);res.raise_for_status()
out=Path('coast');out.mkdir(exist_ok=True)
(out/'source.txt').write_text(url+' '+hashlib.sha256(res.content).hexdigest())
z=zipfile.ZipFile(io.BytesIO(res.content))
f=shapefile.Reader(**{k:io.BytesIO(z.read('ne_10m_ocean.'+k)) for k in ('shp','shx','dbf')})
ocean=[shapely.geometry.shape(s.__geo_interface__) for s in f.shapes()]
for g in ocean:shapely.prepare(g)
a=pd.read_csv('lag/liquid_features.csv',dtype={'STATION':str})[['STATION','region','lon','lat']]
geod=Geod(ellps='WGS84')
for radius in [75,150,300]:
 ang=np.tile(np.arange(0.,360,3),50)
 dist=np.repeat(np.sqrt((np.arange(50)+.5)/50)*radius*1000,120)
 def frac(r):
  x,y,_=geod.fwd(np.full(len(ang),r.lon),np.full(len(ang),r.lat),ang,dist)
  return np.logical_or.reduce([shapely.contains_xy(g,x,y) for g in ocean]).mean()
 a['sea'+str(radius)]=a.apply(frac,axis=1)
a.to_csv(out/'ocean.csv',index=False)
print(a.groupby('region').mean(numeric_only=True))
