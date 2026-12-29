"""Fetch seasonal Sentinel-2 reflectance contrasts and canopy proxies for previously selected parent cells."""
import os,sys,time,requests,collections
import numpy as np,pandas as pd,rasterio as rio
from rasterio.warp import transform
from rasterio.windows import Window
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.TIF',GDAL_HTTP_CONNECTTIMEOUT='10',GDAL_HTTP_TIMEOUT='25',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_RETRY_DELAY='1')
part=int(sys.argv[1])
q=np.load('lay16/layers.npz')
d=pd.read_csv('precision/points.csv')
d=d[d.g==1]
p=np.unique(np.floor((46-d.lat)*200+1e-9).astype(int)*5000+np.floor((d.lon-122)*200+1e-9).astype(int))
p=np.intersect1d(p,q['i'].astype(int)*5000+q['j'])[part::16]
errors=collections.Counter()
def err(k,e):
 errors[k]+=1
 if errors[k]==1:print(k,type(e).__name__,str(e)[:120])
def sample(url,lon,lat,r,fn):
 with rio.open(url) as src:
  x,y=transform('EPSG:4326',src.crs,lon,lat)
  i,j=rio.transform.rowcol(src.transform,x,y)
  y0=int(i.min()-r);x0=int(j.min()-r)
  if min(y0,x0)<0 or i.max()+r>=src.height or j.max()+r>=src.width:raise ValueError('edge')
  a=src.read(1,window=Window(x0,y0,int(j.max()+r+1-x0),int(i.max()+r+1-y0)))
  return np.array([fn(a[l-y0-r:l-y0+r+1,k-x0-r:k-x0+r+1]) for l,k in zip(i,j)])
def scene(it,lon,lat):
 try:
  a=it['assets'];bands=[]
  for k in ['scl','nir08','swir16']:
   asset=a[k]
   v=sample(asset['href'],lon,lat,2,lambda a:a.copy())
   if k=='scl':
    good=np.isin(v,[4,5])
    if good.sum()<8:return
   else:
    good&=v>0
    b=asset.get('raster:bands',[{}])[0]
    bands.append(v.astype(float)*b.get('scale',.0001)+b.get('offset',0))
  n,w=bands
  good&=(n>.01)&(w>.005)&(n<1)&(w<1)
  nd=np.where(good,(n-w)/np.maximum(.01,n+w),np.nan)
  import warnings
  with warnings.catch_warnings():
   warnings.simplefilter('ignore')
   return np.where(good.sum((1,2))>=10,np.nanmedian(nd,(1,2)),np.nan)
 except Exception as e:err('scene',e)
def stac(x,y):
 body=dict(collections=['sentinel-2-l2a'],intersects=dict(type='Point',coordinates=[x,y]),datetime='2023-01-01T00:00:00Z/2024-12-31T23:59:59Z',limit=250,query={'eo:cloud_cover':{'lt':40}})
 for k in range(4):
  try:
   r=requests.post('https://earth-search.aws.element84.com/v1/search',json=body,timeout=40)
   r.raise_for_status()
   return sorted(r.json()['features'],key=lambda a:a['properties']['eo:cloud_cover'])
  except Exception as e:err('catalog',e);time.sleep(2**k)
 return []
rows=[]
prior=pd.read_csv(f'old/part{part}.csv')
for h in p:
 i,j=divmod(int(h),5000)
 rr=i*5+np.arange(25)//5;cc=j*5+np.arange(25)%5
 lon=122+(cc+.5)/1000;lat=46-(rr+.5)/1000
 x,y=lon[12],lat[12]
 tab=prior.set_index('fine').loc[rr*30000+cc].reset_index()
 items=stac(float(x),float(y))
 for season in ['S','W']:
  cand={}
  for it in items:
   date=it['properties']['datetime'][:10];m=int(date[5:7])
   if (5<=m<=10)==(season=='S'):cand.setdefault(date,it)
  # Space acquisition dates apart and retain only common scene values.
  chosen=[]
  for day,it in cand.items():
   if all(abs((pd.Timestamp(day)-pd.Timestamp(prev)).days)>=21 for prev in chosen):chosen.append(day)
   if len(chosen)==6:break
  extra=[]
  if tab[[season+str(k) for k in range(6)]].count(axis=1).min()<4:
   # Prioritize spring/autumn to reduce snow masking, then cloud rank.
   for day in sorted(cand,key=lambda v:int(v[5:7]) in [1,2,12]):
    if all(abs((pd.Timestamp(day)-pd.Timestamp(prev)).days)>=7 for prev in chosen+extra):extra.append(day)
    if len(extra)==10:break
  with ThreadPoolExecutor(3) as pool:
   vals=list(pool.map(lambda k:scene(cand[k],lon,lat),extra))
  for k in range(10):
   tab[season+str(6+k)]=vals[k] if k<len(vals) and vals[k] is not None else np.nan
 rows.append(tab)
 print('catalog size',len(items),'clear samples',tab[['S0','W0','crown','trees']].count().tolist())
Path('sat').mkdir(exist_ok=True)
df=pd.concat(rows)
print('counts',df.count().to_dict(),errors)
df.to_csv(f'sat/part{part}.csv',index=False)
