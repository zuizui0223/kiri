import os,re,io,zipfile
os.makedirs('out',exist_ok=True)
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
def xyz(df):
 x,y=np.radians(df.x),np.radians(df.y)
 return np.c_[np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)]

p=pd.concat([pd.read_csv('layer/'+k+'.csv',dtype={'key':str}) for k in ['baseline','prior']]).drop_duplicates('key')
a=pd.DataFrame([s.split()[:6]+[s[60:102].strip()] for s in open('pool/VV.txt',encoding='latin1').readlines()[2:]],columns='key start end z y x name'.split())
for k in 'z y x'.split():a[k]=a[k].astype(float)
a['sep']=12742*np.arcsin(cKDTree(xyz(p)).query(xyz(a))[0]/2)
d=a[(a.sep>10)&(a.z>=300)&(a.start<='20100101')&(a.end>='20101231')].copy()
d.to_csv('out/candidates.csv',index=False)
import rasterio as rio,requests,concurrent.futures as cf
az=np.arange(16)*np.pi/8
rr=np.array([1,2,3,4,5,7,10,15,20,25,30])
pts=[]
for b in d.itertuples():
 x,y=b.x,b.y
 X=x+np.outer(np.sin(az),rr)/(111*np.cos(np.radians(y)))
 Y=y+np.outer(np.cos(az),rr)/111
 pts.append(pd.DataFrame(dict(key=b.key,x=np.r_[x,X.ravel()],y=np.r_[y,Y.ravel()])))
a=pd.concat(pts,ignore_index=True)
def sample(item):
 (i,j),b=item
 name=f'Copernicus_DSM_COG_30_{"N" if j>=0 else "S"}{abs(j):02}_00_{"E" if i>=0 else "W"}{abs(i):03}_00_DEM'
 url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
 for k in range(4):
  try:
   r=requests.get(url,timeout=45)
   if r.status_code==404:
    raise ValueError(url)
   r.raise_for_status()
   with rio.MemoryFile(r.content) as m,m.open() as ds:
    iy,ix=rio.transform.rowcol(ds.transform,b.x.values,b.y.values)
    z=ds.read(1)[np.clip(iy,0,ds.height-1),np.clip(ix,0,ds.width-1)]
    return pd.Series(z,index=b.index)
  except Exception:
   if k==3:raise
import concurrent.futures as cf
with cf.ThreadPoolExecutor(10) as p:
 a['z']=pd.concat(p.map(sample,a.groupby([np.floor(a.x).astype(int),np.floor(a.y).astype(int)])))

z=a.z.values.reshape(len(d),-1)
ring=z[:,1:].reshape(-1,16,len(rr))
local=np.c_[z[:,0],ring[:,:,:5].reshape(len(d),-1)]
d['relief']=np.ptp(local,axis=1)
d['center']=z[:,0]
d['ok']=(d.relief>=300)&(abs(d.z-d.center)<=100)
d.to_csv('out/sites.csv',index=False)
np.savez('out/terrain.npz',ring=ring,rr=rr,az=az)
print(d[['name','z','center','relief','ok']].to_string(index=False))
for folder in ['visibility','precipitation','air_temperature','weather_phenomena']:
 url=f'https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/{folder}/historical/'
 files=re.findall('href="([^"]+zip)"',requests.get(url,timeout=45).text)
 print(folder,files[:1])
 for key in d[d.ok].key:
    paths=[f for f in files if '_'+key+'_' in f]
    if not paths:continue
    z=zipfile.ZipFile(io.BytesIO(requests.get(url+paths[0],timeout=60).content))
    print(folder,key,paths,z.namelist()[:12])
    for f in z.namelist():
        if f.startswith('produkt') or 'Geographie' in f:
            print(z.read(f)[:340])
    break