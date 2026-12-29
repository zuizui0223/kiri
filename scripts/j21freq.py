"""V2.1 terrain-tile MODIS fusion, disk-backed sum/weight for Japan."""
from concurrent.futures import ThreadPoolExecutor
import glob, numpy as np,pandas as pd,rasterio as rio
from pathlib import Path
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from winter100 import md,wf
import j21source
years=sorted(glob.glob('mk/**/k_*.npz',recursive=True))
assert len(years)==19
tabs=set(map(tuple,md.subtiles()))
L=[t for t in j21source.tiles() if t in tabs]
KH,KW=22000,25000
RN,RW=46,122
P=30
w1=np.minimum(np.minimum(np.arange(560)+.5,560-np.arange(560)-.5)/60,1)
w=np.outer(w1,w1).astype(np.float32)
F=[np.load(x) for x in years]
def one(t):
        a,o=t
        k = f"{a:.1f}_{o:.1f}"; A = np.concatenate([x["a_" + k] for x in F if "a_" + k in x.files]); T = pd.to_datetime(np.concatenate([x["d_" + k] for x in F if "d_" + k in x.files]).astype(str)); v = (A < 255).any(0); y = np.full(v.shape, np.nan, np.float32); y[v] = wf.freq(A[:, v], T, np.ones(len(T), bool))[0]; c, r, _, _ = md.twin(a, o); z = np.full((560, 560), np.nan, np.float32)
        reproject(y, z, src_transform=from_origin(-180 + c * md.G, 90 - r * md.G, md.G, md.G), src_crs="EPSG:4326", src_nodata=np.nan, dst_transform=from_origin(o - P * .001, a + .5 + P * .001, .001, .001), dst_crs="EPSG:4326", dst_nodata=np.nan, resampling=Resampling.bilinear)
        return a,o,z,len(T)
Path("kf").mkdir(exist_ok=True)
S,K=[np.memmap(n,mode='w+',shape=(KH,KW),dtype=np.float32) for n in ('sum.dat','weight.dat')]
with ThreadPoolExecutor(3) as pool:
    for a,o,z,n in pool.map(one,L):
        i,j=int(round((RN-a-.5)*1000))-P,int(round((o-RW)*1000))-P
        i0,i1,j0,j1=max(i,0),min(i+560,KH),max(j,0),min(j+560,KW)
        q=z[i0-i:i1-i,j0-j:j1-j];g=np.isfinite(q);u=w[i0-i:i1-i,j0-j:j1-j]
        S[i0:i1,j0:j1]+=np.where(g,q,0)*u
        K[i0:i1,j0:j1]+=g*u
        print('MODIS',a,o,n,int(g.sum()),flush=True)
with rio.open('kf/modis.tif','w',driver='GTiff',width=KW,height=KH,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(122,46,.001,.001),nodata=np.nan,tiled=True,compress='deflate',SPARSE_OK='TRUE') as out:
    for i in range(0,KH,500):
        k=K[i:i+500]
        out.write(np.where(k>0,S[i:i+500]/np.maximum(k,1e-6),np.nan),1,window=rio.windows.Window(0,i,KW,500))
