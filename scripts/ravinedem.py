import numpy as np,pandas as pd,sys,time,requests
from pathlib import Path
q=np.load('lay16/layers.npz')
d=pd.read_csv('precision/points.csv')
d=d[d.g==1]
p=np.unique(np.floor((46-d.lat)*200+1e-9).astype(int)*5000+np.floor((d.lon-122)*200+1e-9).astype(int))
p=np.intersect1d(p,q['i'].astype(int)*5000+q['j'])
lat=46-(p//5000+.5)/200
lon=122+(p%5000+.5)/200
import os,rasterio as rio,pyflwdir
from pyproj import Transformer
from rasterio.warp import reproject,Resampling
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree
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
 flow=pyflwdir.from_dem(dem,nodata=-9999,transform=trans,latlon=False)
 area=flow.upstream_area(unit='km2')
 rr=parent//5000*5+np.arange(25)//5;cc=parent%5000*5+np.arange(25)%5
 u,v=tr.transform(122+(cc+.5)/1000,46-(rr+.5)/1000)
 i=150-(v-cy)/30;j=150+(u-cx)/30
 def sample(i,j):return map_coordinates(dem,[i,j],order=1)
 z=sample(i,j)
 d=pd.DataFrame(dict(fine=rr*30000+cc,z30=z))
 for key,threshold in [('small',.1),('large',.5)]:
  r,c=np.where((area>=threshold)&(dem!=-9999))
  if len(r)==0:return
  dist,k=cKDTree(np.c_[r,c]).query(np.c_[i,j])
  d['dist'+key]=dist*30
  d['rel'+key]=z-dem[r[k],c[k]]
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
 return d
rows=[]
for k in range(part,len(p),12):
 tab=calc(p[k],lat[k],lon[k])
 if tab is not None:rows.append(tab)
print('success',len(rows),'of',len(p[part::12]))
Path('relief').mkdir(exist_ok=True)
pd.concat(rows).to_csv(f'relief/terrain{part}.csv',index=False)
