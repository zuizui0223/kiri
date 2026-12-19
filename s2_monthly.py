import pandas as pd,numpy as np,rasterio as rio,requests,sys,os,time,concurrent.futures as cf
from rasterio.warp import transform,reproject,Resampling
from rasterio.windows import Window
os.makedirs('out',exist_ok=True)
r=pd.read_csv('in/sites.csv',dtype={'key':str})
def download(url,**kwargs):
 for i in range(3):
  try:
   a=requests.get(url,timeout=40,**kwargs);a.raise_for_status();return a
  except Exception:
   if i==2:raise
   time.sleep(2)
def terrain(x,y):
 crs='EPSG:'+str(32601+int((x+180)//6))
 X,Y=transform('EPSG:4326',crs,[x],[y])
 T=rio.transform.from_origin(X[0]-3010,Y[0]+3010,20,20)
 z=np.full((301,301),np.nan,dtype='float32')
 for j in range(int(y-.04),int(y+.04)+1):
  for i in range(int(np.floor(x-.055)),int(np.floor(x+.055))+1):
   name=f"Copernicus_DSM_COG_10_N{j:02d}_00_{'E' if i>=0 else 'W'}{abs(i):03d}_00_DEM"
   raw=download(f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif').content
   with rio.MemoryFile(raw) as m,m.open() as src:
    reproject(rio.band(src,1),z,dst_transform=T,dst_crs=crs,resampling=Resampling.bilinear,init_dest_nodata=False)
 assert np.isfinite(z).all()
 return z,crs,T
def monthly(x,y,m):
 url='https://earth-search.aws.element84.com/v1/search'
 features=[]
 params=dict(collections='sentinel-2-l2a',bbox=f'{x-.0001},{y-.0001},{x+.0001},{y+.0001}',datetime=f'2025-{m:02d}-01T00:00:00Z/2025-{m:02d}-{__import__("calendar").monthrange(2025,m)[1]}T23:59:59Z',limit=100)
 for _ in range(6):
  j=download(url,params=params).json()
  features+=j['features']
  url=next((a['href'] for a in j['links'] if a['rel']=='next'),None)
  if not url:break
  params={}
 dates={}
 for a in features:
  date=a['properties']['datetime'][:10]
  if 'scl' in a['assets']:
   dates.setdefault(date,[]).append(a['assets']['scl']['href'])
 assert dates,'empty catalog'
 for m in range(1,13):
  for day in [8,23]:
   sub=[t for t in dates if int(t[5:7])==m and (int(t[-2:])<=15)==(day==8)]
   if sub:
    for date in sorted(sub,key=lambda t:(abs(int(t[-2:])-day),t)):
     yield date,sorted(dates[date])
def mask(url,crs,T):
 with rio.open(url) as src:
  X,Y=transform(crs,src.crs,[T.c+3010],[T.f-3010])
  i,j=src.index(X[0],Y[0])
  win=Window(j-230,i-230,461,461)
  raw=src.read(1,window=win,boundless=True,fill_value=0)
  q=np.zeros((301,301),dtype='uint8')
  reproject(raw,q,src_crs=src.crs,src_transform=src.window_transform(win),dst_crs=crs,dst_transform=T)
 return q
def process(b):
 try:
  z,crs,T=terrain(b.x,b.y)
  row={'key':b.key,'dem':z[150,150],'dz':z[150,150]-b.z}
  arr={'dem':z}
  ii,jj=rio.transform.rowcol(T,*transform('EPSG:4326',crs,[b.ox],[b.oy]))
  arr['original']=z[ii[0],jj[0]] if 0<=ii[0]<301 and 0<=jj[0]<301 else np.nan
  catalog=[a for m in range(1,13) for a in monthly(b.x,b.y,m)]
  for date,urls in catalog:
   if any(k.startswith(date[:7]) and (int(k[-2:])<=15)==(int(date[-2:])<=15) for k in arr):continue
   combined=np.zeros((301,301),dtype='uint8')
   for url in urls:
    try:
     q=mask(url,crs,T)
     combined=np.where(combined==0,q,combined)
     if (combined!=0).mean()>.95:
      arr[date]=combined;break
    except Exception as e:print('mask',b.key,str(e)[:140])
  print('SITE',b.key,row['dz'],len(arr)-2,flush=True)
  np.savez_compressed('out/'+b.key+'.npz',**arr)
  assert len(arr)>2
 except Exception as e:
  print('FAIL',b.key,repr(e)[:250])
  return b.key
with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='2',GDAL_HTTP_RETRY_DELAY='1',GDAL_HTTP_TIMEOUT='25'):
 import glob
 seen={os.path.basename(p)[:-4] for p in glob.glob('raw/**/*.npz',recursive=True) if len(np.load(p).files)>2}
 def retry(b):
  process(b)
  if os.path.exists('out/'+b.key+'.npz'):
   assert len(np.load('out/'+b.key+'.npz').files)>=10
   for fn in glob.glob('raw/**/'+b.key+'.npz',recursive=True):os.replace('out/'+b.key+'.npz',fn)
 with cf.ThreadPoolExecutor(4) as p:
  list(p.map(retry,r[r.key=='72462593005'].itertuples()))
