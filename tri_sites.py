import pandas as pd,numpy as np,requests,io,os
from pathlib import Path
os.makedirs('out',exist_ok=True)
a=requests.get('https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv',timeout=90)
a.raise_for_status()
h=pd.read_csv(io.BytesIO(a.content),dtype={'USAF':str,'WBAN':str})
h['key']=h.USAF+h.WBAN
h=h.rename(columns={'ELEV(M)':'elev','LAT':'lat','LON':'lon','ICAO':'station'})
h['area']=np.select([h.lat.between(43.7,48.5)&h.lon.between(5,16.7),h.lat.between(21.8,25.5)&h.lon.between(120,122.1)&h.CTRY.eq('TW'),(h.lat.between(-55,11)&h.lon.between(-82,-64)&(h.lon<=np.where(h.lat>0,-70,-64)))],['Alps','Taiwan','Andes'],'other')
h=h[(h.area!='other')&(h.BEGIN<=20240201)&(h.END>=20241201)&(h.elev>=100)].copy()
h['station']='S'+h.key
print('START',h.groupby('area').size().to_dict())
# Exclude stations sent to earlier visibility retrieval even when that retrieval failed.
earliest=pd.read_csv('results/persist_exclusions.csv',dtype={'key':str})
assert len(earliest)==707
used=[earliest]
for path in ['prev/baseline.csv','old/baseline.csv']:
 b=pd.read_csv(path,dtype={'key':str}).dropna(subset=['cif_day','cif_night']).sort_values(['area','z'],ascending=[True,False])
 used.append(b[b.groupby('area').key.transform('size')>=3].groupby('area').head(30))
prior=pd.concat([v[['key','x','y']] for v in used]).drop_duplicates('key')
from sklearn.metrics.pairwise import haversine_distances
h['listed']=h.key.isin(prior.key)
h['nearest']=6371*haversine_distances(np.radians(h[['lat','lon']]),np.radians(prior[['y','x']].dropna())).min(axis=1)
h['unused']=(~h.listed)&(h.nearest>10)
d=h.sort_values('elev',ascending=False).drop_duplicates('station').drop_duplicates(['lat','lon']).reset_index(drop=True)
print('CANDIDATES',len(prior),d.groupby(['area','unused']).size().to_dict())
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
