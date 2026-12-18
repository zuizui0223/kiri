from seq_weather import *
import rasterio,heapq
from scipy.ndimage import gaussian_filter
from functools import lru_cache
@lru_cache(5)
def tile(i,j):
 with rasterio.open(f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM.tif') as ds:
    return ds.read(1)
def landscape(k):
 x,y,_=R[S[k]]
 u,v=np.meshgrid(np.arange(-40,41),np.arange(-40,41))
 r=np.hypot(u,v)
 a=x+u/(1113.2*np.cos(np.deg2rad(y)));b=y+v/1113.2
 raw=np.zeros_like(a)
 for i,j in set(zip(a[r<=40].astype(int),b[r<=40].astype(int))):
    m=(a.astype(int)==i)&(b.astype(int)==j)&(r<=40)
    h=tile(i,j)
    raw[m]=h[np.minimum(((j+1-b[m])*h.shape[0]).astype(int),h.shape[0]-1),((a[m]-i)*h.shape[1]).astype(int)]
 land=(raw>0)&(r<=40)
 z=gaussian_filter(raw.clip(0),1.2)*land
 inside=land&(r<=5)
 assert inside.any(),k
 # Lowest overflow level to the disk edge or a sea pixel.
 q=[];seen=~land|(r>=38.5)
 for i,j in zip(*np.where(seen&(r<40))):heapq.heappush(q,(z[i,j],i,j))
 spill=z.copy()
 offsets=[(i,j,np.hypot(i,j)) for i in [-1,0,1] for j in [-1,0,1] if i or j]
 while q:
    level,i,j=heapq.heappop(q)
    for di,dj,_ in offsets:
        p=i+di;l=j+dj
        if not seen[p,l]:
            seen[p,l]=True
            spill[p,l]=max(level,z[p,l]);heapq.heappush(q,(spill[p,l],p,l))
 # Route uphill source pixels toward the station neighborhood via steepest descent.
 slope=np.zeros_like(z);dest=np.arange(z.size).reshape(z.shape);grid=dest.copy()
 for i,j,d in offsets:
    s=(z-np.roll(z,(i,j),(0,1)))/d
    m=s>slope
    slope[m]=s[m];dest[m]=np.roll(grid,(i,j),(0,1))[m]
 dist=np.full(z.size,np.inf);dist[inside.ravel()]=0
 for n in np.argsort(z.ravel()):
    if land.flat[n] and not inside.flat[n]:
        t=dest.flat[n]
        delta=abs(n-t)
        dist[n]=dist[t]+(.1 if delta in (1,81) else .14142136)
 reach=np.isfinite(dist)&(dist>0)
 lag=np.minimum(5,np.ceil(dist[reach]/1.8).astype(int))
 weights=np.bincount(lag,minlength=6)/inside.sum()
 depth=(spill-z)[inside].mean()
 return np.r_[depth,weights[1:]]
if __name__=='__main__':
 out=np.zeros((57,6))
 for k in range(57):
    if k not in [22,23,24]:out[k]=landscape(k)
 np.save('drainage',out)
 print(np.percentile(out.sum(1),[0,25,50,75,100]),(out[:,0]>0).sum())
