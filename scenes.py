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
def sample(url,size):
 with rio.open(url) as d:
  xx,yy=transform('EPSG:4326',d.crs,X.ravel(),Y.ravel())
  i,j=map(np.asarray,rio.transform.rowcol(d.transform,np.array(xx),np.array(yy)))
  # read the central region at native resolution
  u,v=j.min()-size,i.min()-size
  z=d.read(1,window=Window(int(u),int(v),int(j.max()-u+size+1),int(i.max()-v+size+1)),boundless=True,fill_value=0)
  k=np.arange(-size,size+1)
  return z[(i-v)[:,None,None]+k[:,None],(j-u)[:,None,None]+k]
base='https://planetarycomputer.microsoft.com/api/'
def fetch(item):
 date,url,s=item
 try:
  if 'blob.core' in url: url=get(base+'sas/v1/sign',href=url).json()['href']
  z=sample(url,2 if s=='S' else 1)
  if s=='S': valid=np.isin(z,[2,3,4,5,6,7,8,9]); cloud=np.isin(z,[8,9])
  else: valid=(z&(1+4+32))==0; valid &= z!=0; cloud=(z&8)>0
  n=valid.sum((1,2))
  a=np.where(n>valid.shape[1]**2/2,(valid&cloud).sum((1,2))/np.maximum(n,1),np.nan)
  if np.isfinite(a[0]) and np.isfinite(a).mean()>.50:return date,a
 except Exception as e: return 'err',str(e).split('?')[0][:125]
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
   if key in f['assets'] and margin>items.get(date,(-1,))[0]:items[date]=(margin,f['assets'][key]['href'],f['id'])
 print(s,len(items),'dates',list(items.values())[0][2] if items else '')
 pd.DataFrame([(d,v[2]) for d,v in items.items()],columns=['date','id']).to_csv('out/'+str(idx)+s+'catalog.csv',index=False)
 jobs=[(d,items[d][1],s) for m in sorted(set(d[:7] for d in items)) for d in sorted(d for d in items if d.startswith(m))[:3]]
 rows={};errors=0
 with cf.ThreadPoolExecutor(6) as pool:
  for a in pool.map(fetch,jobs):
   if a is None:continue
   if a[0]=='err':
    errors+=1
    if errors<=2:print(a)
   else:rows[a[0]]=a[1]
   if len(rows)%10==1:print(s,len(rows),'valid')
 print(s,len(rows),'usable',errors,'errors')
 pd.DataFrame(rows).to_csv('out/'+str(idx)+s+'.csv.gz',index=False)
 if rows:
  q=pd.DataFrame(rows).T
  data[s]=q[0].mean()
  data[s+'n']=len(rows)


a=pd.read_csv('obs/humid-Alps/morning.csv',dtype={'id':str}).set_index('id')
b=pd.read_csv('jp/humid-Japan/morning.csv',dtype={'id':str}).set_index('id')
c=pd.read_csv('jp/humid-Tenerife/morning.csv',dtype={'id':str}).set_index('id')
a=pd.concat([a,b[b.z>=300],c[c.z>=300]])
for idx,t in a.iloc[int(sys.argv[1])::10].iterrows():
 x,y=t.x,t.y
 # closest native column, sample inner 0.25 degree grid
 X,Y=np.meshgrid(round(4*x)/4+np.arange(-5,6)/44,round(4*y)/4+np.arange(-5,6)/44)
 X=np.r_[x,X.ravel()];Y=np.r_[y,Y.ravel()]
 data=t.to_dict()
 for trial in range(3):
  try:
   process('S')
   break
  except Exception as e:print(idx,type(e))
 print(idx,data)
 pd.DataFrame([dict(id=idx,**data)]).to_csv('out/'+str(idx)+'_point.csv',index=False)
