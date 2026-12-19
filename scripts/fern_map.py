"""Kyushu S2 anomalies on one UTM52N grid, no duplicated overlaps."""
import glob, numpy as np, rasterio as rio, pandas as pd
from pyproj import Transformer
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from rasterio.enums import Resampling
from rasterio.merge import merge
from pathlib import Path
Path('product').mkdir(exist_ok=True)
merge(sorted(glob.glob('Copernicus*.tif')),dst_path='dem.tif')
H,W=23000,15000
T=rio.transform.from_origin(498000,3770000,20,20)
grid=dict(crs='EPSG:32652',transform=T,width=W,height=H)
def vrt(f,nd,method=Resampling.nearest):
 return WarpedVRT(rio.open(f),**grid,nodata=nd,resampling=method)
sats=[vrt(f,65535) for f in sorted(glob.glob('*_s2cloud_20m.tif'))]
assert len(sats)==17
cover=[vrt(f,0) for f in ['N30.tif','N33.tif']]
dem=vrt('dem.tif',-9999.,Resampling.bilinear)
ll=Transformer.from_crs(32652,4326,always_xy=True)
def blocks():
 for i in range(0,H,400):
  w=Window(0,i,W,min(H-i,400))
  lon,lat=ll.transform(*np.meshgrid(498010+20*np.arange(W),3769990-20*np.arange(i,i+w.height)))
  cell=(np.floor((lat-30)*4).astype(int)*12+np.floor((lon-129)*4).astype(int))
  cell[(lon<129)|(lon>=132)|(lat<30)|(lat>=34)]=192
  yield w,cell
def count(c,x=None):return np.bincount(c,weights=x,minlength=193)
N=np.zeros(193);S=N.copy()
profile=dict(**grid,driver='GTiff',tiled=True,compress='deflate',predictor=2,dtype='int16',nodata=-32768)
pre=0
with rio.open('tmp.tif','w',count=3,**profile) as dst:
 for w,c in blocks():
  n=np.zeros_like(c,dtype='uint16');f=n.copy()
  for a in sats:
   v=a.read(a.count,window=w)
   k=(v>n)&(v<65535)
   if k.any():
    u,b=a.read([1,a.descriptions.index('snow_annual')+1],window=w)
    k&=(u<=10000)&(b<500)
    n[k]=v[k];f[k]=u[k]
  lc=np.maximum(*[a.read(1,window=w) for a in cover])
  ok=(c<192)&(n>=150)&(dem.read(1,window=w)>=200)
  pre+=int(ok.sum())
  ok&=np.isin(lc,[10,20,30,40,90,95])
  N+=count(c[ok]);S+=count(c[ok],f[ok])
  for j,x in enumerate([f,n,lc],1):dst.write(np.where(ok,x.astype('int16'),-32768),j,window=w)
mu=S/np.maximum(N,1)
assert N.sum()>1000000
print('before,after',pre,N.sum(),flush=True)
pd.DataFrame(dict(cell=np.arange(192),pixels=N[:192],mean_pct=mu[:192]/100)).to_csv('product/cells.csv',index=False)
check=np.zeros(193)
with rio.open('tmp.tif') as src,rio.open('product/Kyushu_20m.tif','w',count=3,**profile) as dst:
 dst.descriptions=('cloud_anomaly_pp','n_valid','WorldCover_2021')
 dst.scales=(.01,1,1)
 dst.update_tags(source='Modified Copernicus Sentinel-2 2018-2025 SCL 8+9, GLO-90, ESA WorldCover 2021',reference='floor quarter-degree masked mountain pixel mean, Kyushu bbox only')
 for w,c in blocks():
  a=src.read(window=w)
  ok=a[0]>=0
  a[0,ok]=np.rint(a[0,ok]-mu[c[ok]])
  check+=count(c[ok],a[0,ok])
  dst.write(a,window=w)
assert (abs(check)<=.501*N).all()
