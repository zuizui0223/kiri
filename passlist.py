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
base='https://planetarycomputer.microsoft.com/api/'
def process(s):
 col,key=('sentinel-2-l2a','SCL') if s=='S' else ('landsat-c2-l2','qa_pixel')
 items={}
 for year in (2023,2024):
  a=get(base+'stac/v1/search',collections=col,bbox=f'{x-.001},{y-.001},{x+.001},{y+.001}',datetime=f'{year}-01-01T00:00:00Z/{year}-12-31T23:59:59Z',limit=500).json()
  for f in a['features']:
   if s=='L' and f['id'][:4] not in ('LC08','LC09'):continue
   box=f['bbox']
   margin=min(x-box[0],y-box[1],box[2]-x,box[3]-y)
   date=f['properties']['datetime'][:10]
   if key in f['assets'] and margin>items.get(date,(-1,))[0]:items[date]=(margin,f['assets'][key]['href'],f['id'],f['properties']['datetime'])
 print(s,len(items),'dates',list(items.values())[0][2] if items else '')
 pd.DataFrame([(d,v[2]) for d,v in items.items()],columns=['date','id']).to_csv('out/'+str(idx)+s+'catalog.csv',index=False)
 jobs=[(d,items[d][1],s) for m in sorted(set(d[:7] for d in items)) for d in sorted(d for d in items if d.startswith(m))[:3]]

 for date,_,_ in jobs:
  rows.append([idx,pd.Timestamp(items[date][3]).tz_convert(None).round('h'),date,x,y,items[date][2]])
rows=[]
a=pd.read_csv('obs/humid-Alps/morning.csv',dtype={'id':str}).set_index('id')
b=pd.read_csv('jp/humid-Japan/morning.csv',dtype={'id':str}).set_index('id')
c=pd.read_csv('jp/humid-Tenerife/morning.csv',dtype={'id':str}).set_index('id')
a=pd.concat([a,b[b.z>=300],c[c.z>=300]])
for idx,t in a.iterrows():
 x,y=t.x,t.y

 process('S')
d=pd.DataFrame(rows,columns=['key','utc','date','x','y','scene'])
d.to_csv('index.csv',index=False)
print(len(d),d.utc.nunique())
a.reset_index().rename(columns={'id':'key'}).to_csv('sites.csv',index=False)
