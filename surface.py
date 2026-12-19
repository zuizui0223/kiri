"""Sample GLO-30 terrain at 30 m along WGS84 geodesics."""
import subprocess, concurrent.futures
from pathlib import Path
import rasterio
import pyproj
import numpy as np,pandas as pd
s=pd.read_csv('ranges.csv',dtype={'key':str})
dest=Path('surface')
dest.mkdir(exist_ok=True)
geod=pyproj.Geod(ellps='WGS84')
dx,dy=np.meshgrid(np.arange(-12000,12001,30),np.arange(-12000,12001,30))
az=np.degrees(np.arctan2(dx,dy))
dist=np.hypot(dx,dy)
rays=[]
for r in s.itertuples():
 x,y,_=geod.fwd(np.full(az.shape,r.x),np.full(az.shape,r.y),az,dist)
 rays.append((x,y))
x,y=np.array(rays).transpose(1,0,2,3)
tile=np.floor(y).astype(int)*1000+np.floor(x).astype(int)
def download(code):
 lat,lon=divmod(code,1000)
 name=f'Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM'
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 path=Path(str(code)+'.tif')
 if not path.exists():
  subprocess.run(['curl','-fsSL','--retry','4','--max-time','120',url,'-o',str(path)],check=True)
 return path,url
height=np.full(x.shape,np.nan,dtype=np.float32)
rows=[]
codes=np.unique(tile)
print('tiles',len(codes),flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 for code,(path,url) in zip(codes,pool.map(download,codes)):
  k=tile==code
  with rasterio.open(path) as f:
   j,i=(~f.transform)*(x[k],y[k])
   a=f.read(1,masked=True).filled(np.nan)
   height[k]=a[np.clip(np.floor(i).astype(int),0,f.height-1),np.clip(np.floor(j).astype(int),0,f.width-1)]
   rows.append([code,url,f.width,f.height,k.sum()])
  print(code,flush=True)
assert np.isfinite(height).all() and height.min()>-100 and height.max()<5000

np.savez_compressed(dest/'grid.npz',height=height,keys=s.key.to_numpy(dtype=str))
pd.DataFrame(rows,columns='tile url width height samples'.split()).to_csv(dest/'tiles.csv',index=False)
