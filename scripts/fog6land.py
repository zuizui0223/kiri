"""Compute terrain once for both matched sites and national GeoTIFFs."""
import numpy as np,pandas as pd,rasterio
from pathlib import Path
from scipy.signal import fftconvolve
from scipy.ndimage import minimum_filter,maximum_filter
from realfog import kernels
q=np.load('p/px.npz')
i,j,z=q['i'].astype(int),q['j'].astype(int),q['z']
D=pd.DataFrame(dict(i=i,j=j,z=z))
m=np.zeros((4400,5000),'f')
lo=m.copy()
hi=m.copy()
for f in sorted(Path('dem').glob('*.tif')):
 a,b=map(int,f.stem.split('_'))
 if not (24<=a<46 and 122<=b<147):continue
 with rasterio.open(f) as src:
  t=src.read(1).astype('f')
  t=t.reshape(200,t.shape[0]//200,200,t.shape[1]//200)
  r,c=(45-a)*200,(b-122)*200
  for arr,op in zip([m,lo,hi],[np.mean,np.min,np.max]):
   arr[r:r+200,c:c+200]=op(t,axis=(1,3))
bad=hi[i,j]<=0
print('DEM coverage',len(i),bad.sum())
assert bad.mean()<.02
D=D.loc[~bad].copy()
parts=[]
for band,g in D.groupby(D.i//200):
 r0=max(0,band*200-55);r1=min(len(m),band*200+255)
 c0=max(0,g.j.min()-80);c1=min(m.shape[1],g.j.max()+81)
 sl=np.s_[r0:r1,c0:c1]
 r,c=g.i.values-r0,g.j.values-c0
 lat=45.5-band
 sec,gx,gy=kernels(lat)
 y,x=np.mgrid[-10:11,-15:16]
 fp=np.hypot(y,x*np.cos(np.radians(lat)))*.556<=5
 def conv(k):return fftconvolve(m[sl],k[::-1,::-1].astype('f'),mode='same')[r,c]
 g=g.copy()
 g['zm']=conv(fp/fp.sum())
 g['zlo']=minimum_filter(lo[sl],footprint=fp)[r,c]
 g['zhi']=maximum_filter(hi[sl],footprint=fp)[r,c]
 for n,k in enumerate([*sec,gx,gy]):g['k'+str(n)]=conv(k)
 parts.append(g)
 print('band',band,len(g))
G=pd.concat(parts,ignore_index=True)
G['elev']=G.z/1000
G['above']=(G.z-G.zm)/1000
G['pos']=(G.z-G.zlo)/(G.zhi-G.zlo).clip(lower=1)
G['la']=46-(G.i+.5)/200
G['lo']=122+(G.j+.5)/200
Path('land').mkdir(exist_ok=True)
G.to_pickle('land/jp.pkl')
