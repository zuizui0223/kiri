import pandas as pd,numpy as np,requests,io,os
from pathlib import Path
os.makedirs('out',exist_ok=True)
d=pd.DataFrame([
('467530',120.8132,23.5082,2413.4),('467550',120.9595,23.4876,3844.8),('467650',120.9081,23.8813,1017.5),('466910',121.5297,25.1826,837.6),('466930',121.5445,25.1621,607.1),('467620',121.5583,22.037,324.)],columns=['station','lon','lat','elev'])
d.station='C'+d.station
d['area']='Taiwan'
d['unused']=False
d['nearest']=0.
import rasterio as rio
from global_land_mask import globe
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
 name=f'Copernicus_DSM_COG_30_{"N" if j>=0 else "S"}{abs(j):02}_00_{"E" if i>=0 else "W"}{abs(i):03}_00_DEM'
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
with cf.ThreadPoolExecutor(10) as p:
 a['z']=pd.concat(p.map(sample,a.groupby([np.floor(a.x).astype(int),np.floor(a.y).astype(int)])))
assert a.z.between(-300,7200).all()
rows=[]
for key,g in a.groupby('station'):
 z=g.z.values
 rows.append(pd.DataFrame(dict(station=key,angle=np.arange(360),z=z[0],relief=np.ptp(z),bowl=np.median(z[1:17])-z[0],rise=z[0]-z[17:].reshape(360,5).mean(axis=1),sea=np.load('out/'+key+'.npy'))))
 os.remove('out/'+key+'.npy')

terrain=pd.concat(rows)
d=d.merge(terrain.drop_duplicates('station')[['station','z','relief']])
print('DEM',d[['station','relief','z','elev']].to_string(index=False))
d=d[(d.relief>=300)&((d.z-d.elev).abs()<=100)].copy()
print('RELIEF',d.groupby(['area','unused']).size().to_dict())
d['x']=d.lon
d['y']=d.lat
import glob

from pathlib import Path
from scripts.mci_pilot import load_climatology,point_layers
files=sorted(glob.glob('acc/**/*npz',recursive=True))
print(files)
with np.load(files[0]) as f:print(f.files,[(k,f[k].shape) for k in f.files if k!='meta'])
for f in files:
 p=Path(f)
 print(p.name)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[d[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','cif_night','below_lowest_level_share']:d[k]=v[k]
d['strict']=(d.below_lowest_level_share==0)&np.isfinite([w for k,w in v.items() if k.startswith('cif_') and k!='cif_dry']).all(0)

d=d.dropna(subset=['cif_annual'])
print('MCI',d.groupby(['area','unused']).size().to_dict())
d.to_csv('out/sites.csv',index=False)
terrain[terrain.station.isin(d.station)].to_csv('out/terrain.csv.gz',index=False)
