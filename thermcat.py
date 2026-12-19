import requests as r,numpy as np,rasterio as rio,sys,os,io,pandas as pd,concurrent.futures as cf
from rasterio.warp import transform
from rasterio.windows import Window
from scipy.stats import spearmanr
os.makedirs('out',exist_ok=True)
region='Japan'
x,y={'Taiwan':(120.81,23.51),'Tenerife':(-16.55,28.35),'Japan':(138.73,35.36)}[region]
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_TIMEOUT='20',GDAL_HTTP_MAX_RETRY='1',GDAL_NUM_THREADS='1')
def get(url,**params):
 a=r.get(url,params=params,timeout=35)
 if not a.ok: raise ValueError(a.status_code,a.text[:80])
 return a
import time
base='https://planetarycomputer.microsoft.com/api/'
sites=pd.read_csv('obs/eligible.csv',dtype={'key':str})
# Geographic priorities fixed without consulting reference frequencies.
sites=sites[~sites.area.isin(['Appalachia','Rockies','NewEngland','Cascades'])]
areas=sites.groupby('area').size().sort_values(ascending=False)
sel=areas[areas>=3].index[:4]
sites=sites[sites.area.isin(sel)].sort_values(['area','z'],ascending=[True,False]).groupby('area').head(8)
sites.to_csv('out/sites.csv',index=False)
print(sites[['key','area','name','z']])
def catalog(job):
 row,s,year=job
 x,y=row.x,row.y
 col,key=('sentinel-2-l2a','SCL') if s=='S' else ('landsat-c2-l2','qa_pixel')
 for trial in range(5):
  try:
   a=get(base+'stac/v1/search',collections=col,bbox=f'{x-.001},{y-.001},{x+.001},{y+.001}',datetime=f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z',limit=500).json()
   if a['features'] and key not in a['features'][0].get('assets',{}):raise ValueError('fields')
   break
  except Exception as err:
   if trial==4:raise
   time.sleep(2+trial)
 items={}
 for f in a['features']:
  if s=='L' and f['id'][:4] not in ('LC08','LC09'):continue
  b=f['bbox'];margin=min(x-b[0],y-b[1],b[2]-x,b[3]-y)
  t=pd.Timestamp(f['properties']['datetime']).tz_convert(None)
  m=t.month
  rank=(abs(t.day-15),-margin,f['id'])
  if 'trad' in f['assets'] and 'mtl.txt' in f['assets'] and key in f['assets'] and (m not in items or rank<items[m][0]):
   items[m]=(rank,[row.key,x,y,s,t,t.round('h'),f['id'],f['assets'][key]['href'].split('?')[0],f['assets']['trad']['href'].split('?')[0],f['assets']['mtl.txt']['href'].split('?')[0]])
 return [v[1] for v in items.values()]
jobs=[(row,s,y) for row in sites.itertuples() for s in 'L' for y in range(2017,2026)]
with cf.ThreadPoolExecutor(6) as pool:
 records=[v for a in pool.map(catalog,jobs) for v in a]
d=pd.DataFrame(records,columns=['key','x','y','sensor','stamp','utc','scene','href','trad','mtl'])
print(d.groupby(['key','sensor']).size(),len(d),d.utc.nunique())
d=d[(d.utc.dt.month+d.utc.dt.year)%2==0].reset_index(drop=True)
print(len(d),d.utc.nunique())
d.to_csv('out/index.csv',index=False)
