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
import re,time
import glob
part=99
d=pd.read_csv('in/index.csv',dtype={'key':str})
def sign(u):return get(base+'sas/v1/sign',href=u).json()['href']
def constants(sensor):
 for url in d.loc[d.scene.str.startswith(sensor),'mtl'].drop_duplicates().iloc[:5]:
  try:
   meta=get(sign(url)).text
   return [float(re.search(k+r'_CONSTANT_BAND_10\s*=\s*([\d.]+)',meta)[1]) for k in ['K1','K2']]
  except Exception as e:print('MTL',type(e))
 raise RuntimeError(sensor)
K={s:constants(s) for s in d.scene.str[:4].unique()}
print('constants',K)
def read(i):
 row=d.loc[i]
 for attempt in range(4):
  try:
   q=sample(sign(row.href),1)
   valid=((q&37)==0)&(q!=0)
   if valid[0].sum()<5 or (valid.sum((1,2))>=5).mean()<=.5:return i,None,None,'masked'
   radiance=sample(sign(row.trad),1)*.001
   k1,k2=K[row.scene[:4]]
   tb=k2/np.log1p(k1/np.maximum(.001,radiance))
   cloudy=(q&8)>0
   valid &= (~cloudy)|((tb>150)&(tb<350))
   if valid[0].sum()<5 or (valid.sum((1,2))>=5).mean()<=.5:return i,None,None,'thermal_mask'
   return i,np.where(valid,cloudy.astype('i1'),-1),np.where(valid&cloudy,tb,np.nan).astype('f4'),'ok'
  except Exception as e:
   print('retry',i,type(e).__name__)
   time.sleep(1+attempt*2)
 return i,None,None,'error'
os.makedirs('tiles/retry',exist_ok=True)
log=[];arr={}
old=glob.glob('tiles/*/log*.csv')
for f in old:
 a=pd.read_csv(f)
 a[a.flag!='error'].to_csv(f,index=False)
ids0=set(pd.concat([pd.read_csv(f) for f in old]).i)
for key,g in d.groupby('key'):
 ids=[i for i in g.index if i not in ids0]
 if not ids:continue
 x,y=g.iloc[0][['x','y']]
 X,Y=np.meshgrid(round(4*x)/4+np.arange(-5,6)/44,round(4*y)/4+np.arange(-5,6)/44)
 X=np.r_[x,X.ravel()];Y=np.r_[y,Y.ravel()]
 with cf.ThreadPoolExecutor(5) as pool:
  for i,cloud,tb,flag in pool.map(read,ids):
   if flag=='ok':arr[str(i)]=np.stack([cloud,tb])
   log.append([i,flag])
print('status',pd.DataFrame(log)[1].value_counts())
pd.DataFrame(log,columns=['i','flag']).to_csv('tiles/retry/log%d.csv'%part,index=False)
np.savez_compressed('tiles/retry/tiles%d.npz'%part,**arr)
print(log)
