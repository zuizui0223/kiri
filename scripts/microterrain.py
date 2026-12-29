import os,sys,time,requests,numpy as np,pandas as pd,rasterio as rio
from pathlib import Path
from pyproj import Transformer
from rasterio.warp import reproject,Resampling
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif',GDAL_HTTP_CONNECTTIMEOUT='12',GDAL_HTTP_TIMEOUT='40',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_RETRY_DELAY='2')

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
 # Strictly descending D8 paths on the local 9 km patch. No sink filling.
 rows,cols=np.indices(dem.shape)
 dest=rows*301+cols
 best=np.zeros_like(dem)
 for u in (-1,0,1):
  for v in (-1,0,1):
   if u==v==0:continue
   other=np.roll(dem,(-u,-v),(0,1))
   drop=(dem-other)/np.hypot(u,v)
   use=(drop>best)&(other!=-9999)&(rows+u>=0)&(rows+u<301)&(cols+v>=0)&(cols+v<301)
   dest[use]=((rows+u)*301+cols+v)[use]
   best[use]=drop[use]
 order=np.argsort(dem.ravel())[::-1]
 area=flow(dest.ravel(),order).reshape(dem.shape)*900.
 # Candidate channels above 0.1 km2. Exclude flat water at sea level.
 a,b=np.where((area>=1e5)&(dem>0))
 z=sample(i,j)
 stream=np.zeros(len(i))
 if len(a):
  dist=30*np.hypot(i[:,None]-a,j[:,None]-b)
  stream=np.exp(-dist/120-np.abs(z[:,None]-dem[a,b])/25).max(1)
 # Subchannel convergence near a slope break as potential seepage only.
 from scipy.ndimage import uniform_filter,maximum_filter
 seep=np.clip(area/45000,0,1)*np.clip((uniform_filter(best,11)-best)/.25,0,1)*(area<1e5)*(dem>0)
 return pd.DataFrame(dict(fine=rr*30000+cc,stream=stream,seep=map_coordinates(maximum_filter(seep,3),[i,j],order=1)))

from numba import njit
@njit
def flow(destination,order):
 a=np.ones(len(destination))
 for k in order:
  if destination[k]!=k:a[destination[k]]+=a[k]
 return a
d=pd.concat([pd.read_csv(p) for p in Path('env').glob('*.csv')]).drop_duplicates('fine')
parents=np.sort(d.parent.unique())
L=[]
for k,h in enumerate(parents):
 if k%100==0:print('catchments',k,len(parents))
 r=calc(h,46-(h//5000+.5)/200,122+(h%5000+.5)/200)
 assert r is not None
 L.append(r)
d=d.merge(pd.concat(L),on='fine',how='left',validate='one_to_one')
assert d[['stream','seep','cover','slope']].notna().all().all()
d[['fine','stream','seep']].to_pickle('hydro.pkl')
print(d[['stream','seep','cover','slope']].describe())
