"""Sample GLO-30 terrain at 30 m along WGS84 geodesics."""
import subprocess, concurrent.futures
from pathlib import Path
import rasterio
import pyproj
import numpy as np,pandas as pd
import json,sys
from scipy.ndimage import gaussian_filter1d
if not Path('external.csv').exists():sys.exit()
s=pd.read_csv('external.csv',dtype={'key':str})
if s.empty:sys.exit()
dest=Path('out')
dest.mkdir(exist_ok=True)
az,dist=np.meshgrid(np.arange(0,360,5),np.arange(0,30001,30),indexing='ij')
geod=pyproj.Geod(ellps='WGS84')
rays=[]
for r in s.itertuples():
 x,y,_=geod.fwd(np.full(az.shape,r.x),np.full(az.shape,r.y),az,dist)
 rays.append((x,y))
x,y=np.array(rays).transpose(1,0,2,3)
tile=np.floor(y).astype(int)*1000+np.floor(x).astype(int)
def download(code):
 lat,lon=divmod(code+500,1000)
 lon-=500
 name=f"Copernicus_DSM_COG_10_N{lat:02d}_00_{'W' if lon<0 else 'E'}{abs(lon):03d}_00_DEM"
 url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
 path=Path(str(code)+'.tif')
 if not path.exists():
  result=subprocess.check_output(['curl','-sSL','--retry','4','--max-time','120',url,'-w','%{http_code}','-o',str(path)])
  if result==b'404':
   path.unlink()
   return None,url
  assert result==b'200',result
 return path,url
height=np.full(x.shape,np.nan,dtype=np.float32)
rows=[]
codes=np.unique(tile)
print('tiles',len(codes),flush=True)
with concurrent.futures.ThreadPoolExecutor(6) as pool:
 for code,(path,url) in zip(codes,pool.map(download,codes)):
  k=tile==code
  if path is None:
   height[k]=0
   rows.append([code,url,0,0,k.sum()])
   continue
  with rasterio.open(path) as f:
   j,i=(~f.transform)*(x[k],y[k])
   a=f.read(1,masked=True).filled(np.nan)
   height[k]=a[np.clip(np.floor(i).astype(int),0,f.height-1),np.clip(np.floor(j).astype(int),0,f.width-1)]
   rows.append([code,url,f.width,f.height,k.sum()])
  print(code,flush=True)
assert np.isfinite(height).all() and height.min()>-500 and height.max()<9000
np.savez_compressed(dest/'transects.npz',height=height,keys=s.key.to_numpy(dtype=str),az=az[:,0],dist=dist[0])
pd.DataFrame(rows,columns='tile url width height samples'.split()).to_csv(dest/'sources.csv',index=False)
s['dem']=height[:,0,0]
s['difference']=s.dem-s.z
s.to_csv(dest/'station_check.csv',index=False)
print(s[['area','key','z','dem','difference']])

f={'dist':dist[0]}
def terrain(H,sigma):
    a=gaussian_filter1d(H,sigma,axis=2,mode='nearest')[:,:,::-1]
    ascent=np.maximum(np.diff(a,axis=2),0)
    gain=ascent.sum(axis=2)
    final=ascent[:,:1000][:,:,-100:].sum(axis=2)
    # Excess over site and maximum obstruction angle from 300 m to 30 km.
    excess=a[:,:,:-10]-a[:,:,-1:]
    ridge=np.maximum(0,excess.max(axis=2))
    angle=np.maximum(0,(excess/f['dist'][10:][::-1]).max(axis=2))
    net=a[:,:,-1]-a[:,:,0]
    return dict(gain=gain,final=final,ridge=ridge,angle=angle,net=net)

for key,values in terrain(height.astype(float),3).items():
 s[key]=values.mean(axis=1)
beta=json.load(open('fixed30.json'))
s['delta']=sum(s[k]*v for k,v in beta.items())
s['adjusted']=s.cif_day+s.delta
s.to_csv('out/pred.csv',index=False)
