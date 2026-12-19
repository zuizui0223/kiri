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
x,y=15.7,50.74
X,Y=np.meshgrid(x+np.linspace(-.08,.08,45),y+np.linspace(-.08,.08,45))
a=get(base+'stac/v1/search',collections='landsat-c2-l2',bbox='15.699,50.739,15.701,50.741',datetime='2023-06-01T00:00:00Z/2023-09-30T23:59:59Z',limit=10).json()
for f in a['features'][:5]:
 print(f['id'],list(f['assets']))
 def band(k):
  u=f['assets'][k]['href']
  return sample(get(base+'sas/v1/sign',href=u).json()['href'],1)
 k=next(k for k,v in f['assets'].items() if 'TRAD' in v['href'])
 print(str(f['assets'][k])[:420])
 q=band('qa_pixel')
 t=band(k)
 for z in [t[(q&8)>0],t[(q&8)==0]]:
  if len(z):print('stats',len(z),(z>0).mean(),np.percentile(z,[10,50,90]))
