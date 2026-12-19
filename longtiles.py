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
import time
d=pd.read_csv('in/index.csv',dtype={'key':str})
idx=sorted(d.key.unique())[int(sys.argv[1])]
a=d[d.key==idx].copy()
x,y=a.x.iloc[0],a.y.iloc[0]
X,Y=np.meshgrid(round(4*x)/4+np.arange(-5,6)/44,round(4*y)/4+np.arange(-5,6)/44)
X=np.r_[x,X.ravel()];Y=np.r_[y,Y.ravel()]
def read(row):
 for retry in range(3):
  v=fetch((row.scene,row.href,row.sensor))
  if v is None:return ('masked',np.nan,np.nan,0)
  if v[0]!='err':
   w=v[1];return ('ok',w[0],np.nanmean(w[1:]),np.isfinite(w[1:]).sum())
  time.sleep(retry+1)
 print('error',row.scene,v[1][:80]);return ('error',np.nan,np.nan,0)
with cf.ThreadPoolExecutor(5) as pool:
 vals=list(pool.map(read,a.itertuples()))
a[['status','station','cell','valid']]=pd.DataFrame(vals,index=a.index)
print(idx,a.groupby(['sensor','status']).size())
a.drop(columns='href').to_csv('out/'+idx+'.csv',index=False)
assert set(a[a.status=='ok'].sensor)==set('SL')
