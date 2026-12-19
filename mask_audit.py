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
part=int(sys.argv[1])
d=pd.read_csv('in/index.csv',dtype={'key':str})
def sign(u):return get(base+'sas/v1/sign',href=u).json()['href']
e=pd.read_csv('ref/events.csv.gz')
assert (e.scene==d.scene).all()
def fail(q,mask):
 v=((q&mask)==0)&(q!=0)
 return int(v[0].sum()<5 or (v.sum((1,2))>=5).mean()<=.5)
def read(i):
 for attempt in range(3):
  try:
   q=sample(sign(d.loc[i,'href']),1)
   return [i,fail(q,37),fail(q,5),fail(q,33),fail(q,1),np.mean((q[0]&32)>0),np.mean((q&32)>0)]
  except Exception as err:time.sleep(2)
 return [i]+[np.nan]*6
log=[]
for key,g in d.groupby('key'):
 ids=g.index[(g.index%6==part)&(e.loc[g.index,"flag"].values=="masked")].tolist()
 if not ids:continue
 x,y=g.iloc[0][['x','y']]
 X,Y=np.meshgrid(round(4*x)/4+np.arange(-5,6)/44,round(4*y)/4+np.arange(-5,6)/44)
 X=np.r_[x,X.ravel()];Y=np.r_[y,Y.ravel()]
 with cf.ThreadPoolExecutor(5) as pool:
  log.extend(pool.map(read,ids))
a=pd.DataFrame(log,columns=['i','masked','without_snow','without_cirrus','fill_only','snow_station','snow_all'])
print(a.describe())
a.to_csv('out/mask%d.csv'%part,index=False)
