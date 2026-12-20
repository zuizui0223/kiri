import pandas as pd,numpy as np,os,sys,glob
from pathlib import Path
os.makedirs('out',exist_ok=True)
sys.path.insert(0,'frozen')
from scripts.mci_pilot import load_climatology,point_layers
d=pd.read_csv('obs/pool.csv',dtype={'key':str})
h=pd.read_csv('obs/raw_hours.csv.gz',dtype={'id':str},parse_dates=['t'])
h['month']=h.t.dt.month
q=h.groupby('id').agg(n=('fog','size'),months=('month','nunique'),x=('x','first'),y=('y','first'),z=('z','first'),sep=('sep','first'),fog=('fog','mean')).reset_index().rename(columns={'id':'key'})
z=q.merge(d[['key','yr','name']],on='key')
z=z[(z.n>=100)&(z.months>=10)&(z.z>=300)&(z.sep>10)].copy()
print('OBS_ELIGIBLE',len(z),flush=True)
for f in glob.glob('acc/**/*npz',recursive=True):
 p=Path(f)
 if p.parent!=Path('acc'):p.rename('acc/'+p.name)
cl=load_climatology('acc')
v=point_layers(cl,*[z[k].values for k in ['x','y','z']])
for k in ['cif_annual','cif_day','cif_night','below_lowest_level_share']:z[k]=v[k]
z=z.dropna(subset=['cif_day'])
d=z.rename(columns={'key':'station','x':'lon','y':'lat'})
import rasterio as rio,requests
from global_land_mask import globe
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
 name=f"Copernicus_DSM_COG_10_{'N' if j>=0 else 'S'}{abs(j):02}_00_{'E' if i>=0 else 'W'}{abs(i):03}_00_DEM"
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 for k in range(4):
  try:
   r=requests.get(url,timeout=45)
   if r.status_code==404:
    if not globe.is_ocean(b.y.values,b.x.values).all():
     print('unavailable',name)
     return pd.Series(np.nan,index=b.index)
    return pd.Series(0.,index=b.index)
   r.raise_for_status()
   with rio.MemoryFile(r.content) as m,m.open() as ds:
    iy,ix=rio.transform.rowcol(ds.transform,b.x.values,b.y.values)
    z=ds.read(1)[np.clip(iy,0,ds.height-1),np.clip(ix,0,ds.width-1)]
    return pd.Series(z,index=b.index)
  except Exception:
   if k==3:raise
import concurrent.futures as cf
with cf.ThreadPoolExecutor(3) as p:
 a['z']=pd.concat(p.map(sample,a.groupby([np.floor(a.x).astype(int),np.floor(a.y).astype(int)])))
bad=a.loc[~a.z.between(-500,9000),'station'].unique()
print('Excluded incomplete DEM',bad)
a=a[~a.station.isin(bad)]
z=z[~z.key.isin(bad)]
z.to_csv('out/eligible.csv',index=False)
if a.empty:sys.exit()
rows=[]
for key,g in a.groupby('station'):
 heights=g.z.values
 h0=heights[1:].reshape(len(theta),50)
 path=np.c_[h0[:,::-1],np.repeat(heights[0],len(theta))]
 climb=np.maximum(0,np.diff(path,axis=1)).sum(axis=1)
 rows.append(pd.DataFrame(dict(station=key,angle30=np.arange(0,360,5),h30=heights[0],relief=np.ptp(heights),net=heights[0]-h0[:,9::10].mean(axis=1),climb=climb,ridge=path.max(axis=1)-heights[0])))
pd.concat(rows).to_csv('out/paths.csv',index=False)
print(len(rows))

paths=pd.concat(rows)
z=pd.read_csv('out/eligible.csv',dtype={'key':str})
geo=paths.groupby('station')[['h30','relief']].first()
z=z.join(geo,on='key')
z=z[(abs(z.z-z.h30)<=100)&(z.relief>=300)].drop(columns=['h30','relief']).sort_values('key')
z.to_csv('out/eligible.csv',index=False)
z.to_csv('out/baseline.csv',index=False)
hours=pd.read_csv('obs/raw_hours.csv.gz',dtype={'id':str})
hours[hours.id.isin(z.key)].to_csv('out/hours.csv.gz',index=False)
print('DEM_ELIGIBLE',len(z))
print(z[['key','name','x','y','z','n']].to_csv(index=False))
