import os,sys,time,requests,numpy as np,pandas as pd,rasterio as rio
from pathlib import Path
from pyproj import Transformer
from rasterio.warp import reproject,Resampling
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_CONNECTTIMEOUT='12',GDAL_HTTP_TIMEOUT='40',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_RETRY_DELAY='2')
part=int(sys.argv[1])
def fetch(a,b):
 name=f'Copernicus_DSM_COG_10_N{a:02d}_00_E{b:03d}_00_DEM'
 path=Path(name+'.tif')
 if not path.exists():
  for k in range(3):
   try:
    r=requests.get('https://copernicus-dem-30m.s3.amazonaws.com/'+name+'/'+name+'.tif',timeout=60)
    if r.status_code==404:return None
    r.raise_for_status()
    path.write_bytes(r.content);break
   except Exception:time.sleep(3)
 return path
def calc(parent,y,x):
 epsg=32600+int((x+180)//6)+1
 tr=Transformer.from_crs(4326,epsg,always_xy=True)
 cx,cy=tr.transform(x,y)
 trans=rio.transform.from_origin(cx-4515,cy+4515,30,30)
 dem=np.full((301,301),-9999,dtype='f4')
 for a in range(int(y-.05),int(y+.05)+1):
  for b in range(int(x-.07),int(x+.07)+1):
   path=fetch(a,b)
   if path is None:continue
   with rio.open(path) as src:
    reproject(rio.band(src,1),dem,dst_transform=trans,dst_crs=f'EPSG:{epsg}',resampling=Resampling.bilinear,dst_nodata=-9999,init_dest_nodata=False)
 if (dem[70:-70,70:-70]==-9999).any():return
 rr=parent//5000*5+np.arange(25)//5;cc=parent%5000*5+np.arange(25)%5
 u,v=tr.transform(122+(cc+.5)/1000,46-(rr+.5)/1000)
 i=150-(v-cy)/30;j=150+(u-cx)/30
 def sample(i,j):return map_coordinates(dem,[i,j],order=1)
 z=sample(i,j)
 d=pd.DataFrame(dict(fine=rr*30000+cc,z30=z))
 # True north corrected for UTM grid convergence.
 xn,yn=tr.transform(x,y+.001)
 ang=np.arange(32)*np.pi/16+np.arctan2(xn-cx,yn-cy)
 radius=np.r_[np.arange(30,331,30),np.arange(390,901,60),np.arange(1000,2201,100)]
 profile=sample(i[:,None,None]-np.cos(ang)[None,:,None]*radius/30,j[:,None,None]+np.sin(ang)[None,:,None]*radius/30)
 horizon=np.arctan(np.maximum(0,((profile-z[:,None,None])/radius).max(axis=2)))
 d['steep']=np.rad2deg(horizon.max(1))
 d['gx']=(sample(i,j+1)-sample(i,j-1))/60
 d['gy']=(sample(i-1,j)-sample(i+1,j))/60
 for k in range(32):d['h'+str(k)]=horizon[:,k]
 d['slope']=np.arctan(np.hypot(d.gx,d.gy))
 d['tpi']=z-profile[:,:,(radius>=300)&(radius<=900)].mean((1,2))
 return d

d=pd.read_csv('match/sites.csv')
d['parent']=5000*d.i+d.j
parents=np.sort(d.parent.unique())[part::8]
d=d[d.parent.isin(parents)].copy()
L=[]
for h in parents:
 r=calc(h,46-(h//5000+.5)/200,122+(h%5000+.5)/200)
 if r is not None:L.append(r)
d=d.merge(pd.concat(L),on='fine')
print('terrain',len(d))
for (a,b),g in d.groupby([np.ceil(d.lat/10),np.floor(d.lon/10)]):
 tile=f'{int(a*10):02d}N_{int(b*10):03d}E'
 def url(k):return f'https://storage.googleapis.com/earthenginepartners-hansen/GFC-2024-v1.12/Hansen_GFC-2024-v1.12_{k}_{tile}.tif'
 with rio.open(url('treecover2000')) as cov,rio.open(url('lossyear')) as los:
  for ix,r in g.iterrows():
   i,j=cov.index(r.lon,r.lat)
   window=Window(j-4,i-4,9,9)
   x=cov.read(1,window=window).astype(float)/100
   l=los.read(1,window=window)
   if x.shape!=(9,9):continue
   canopy=x*(l==0)
   d.loc[ix,'cover']=canopy[3:6,3:6].mean()
   d.loc[ix,'patch']=canopy.std()
   d.loc[ix,'loss']=(l>0).mean()
print('canopy',d.cover.count())
Path('env').mkdir(exist_ok=True)
d.to_csv(f'env/extra{part}.csv',index=False)
