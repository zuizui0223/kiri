"""Survey design only. Do not use clustered satellite estimates as ground truth."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
from scipy.ndimage import map_coordinates, uniform_filter
import cloudline as c
from cloudline import POS, POSE

out=Path('crop32')
out.mkdir(exist_ok=True)
proj=Transformer.from_crs(4326,32652,always_xy=True)
inv=Transformer.from_crs(32652,4326,always_xy=True)

def geometry(n,ds):
    # Invert the cloudline camera projection. Distances already include curvature.
    W,H=960,(720 if n in (101,1058) else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero((z>=600)&(d<8000))
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[58 if n==1058 else n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)

    i,j=rio.transform.rowcol(ds.transform,east,north)
    inside=(i>=0)&(i<ds.height)&(j>=0)&(j<ds.width)
    idx=np.full(L.shape,-1,int)
    idx[y[inside],x[inside]]=i[inside]*ds.width+j[inside]
    return idx,L,z,d

from PIL import Image
with rio.open('gr/Kuju.tif') as ds:
    idx,L,z,d=geometry(101,ds)
    labels=ds.read(1).astype(int)
    ii,jj=np.indices(labels.shape)
    lon,lat=inv.transform(ds.transform.c+100*jj+50,ds.transform.f-100*ii-50)
dem=np.load('terrain/dem101.npz')
Z=np.where(dem['z']==-9999,np.nan,dem['z']/10.)
Q=2**14*256
h=map_coordinates(Z,[(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*Q-int(dem['y0'])*256-.5,(lon+180)/360*Q-int(dem['x0'])*256-.5],order=1,cval=np.nan)
valid=(idx>=0)&(labels.flat[idx]>=-1)
# Exclude buildings, vehicles, foreground tree on right, pole and image edges.
y,x=np.indices(idx.shape)
safe=(x>=50)&(x<800)&(y<332)&((x<561)|(x>583))&(d>=700)
safe &= valid & (z//50==h.flat[idx]//50)
count=np.bincount(idx[safe],minlength=h.size)
u=np.flatnonzero(count>=200)
parts=[np.flatnonzero((idx==k)&safe) for k in u]
old=np.unique(L[L>0])
parts.extend(np.flatnonzero(L==k) for k in old)
al=np.concatenate(parts)
sp=np.cumsum([0]+list(map(len,parts)))[:-1]
a=np.load(c.G1('rd/**/101.npz'))
T=pd.DatetimeIndex(a['t'])
keep=np.flatnonzero((T.month>=5)&(T.month<=10)&T.hour.isin([9,12,15]))
files={f.stem:f for f in Path('im').rglob('*.jpg')}
S=a['shift'][keep]
T=T[keep]
print('DATA',len(T),len(u),len(files))
X=np.empty((len(T),len(al)),np.float32)
for k,t in enumerate(T):
    im=c.moved(np.asarray(Image.open(files[t.strftime('%Y%m%d%H%M')]).convert('L')),S[k])
    X[k]=c.hp(im.astype(np.float32)).ravel()[al]
energy=np.sqrt(np.maximum(np.add.reduceat(X**2,sp,1),1e-6))
amp=energy/np.sqrt(np.array(list(map(len,parts))))
rho=np.empty_like(energy)
ratio=np.empty_like(amp)
for k,t in enumerate(T):
    ix=np.flatnonzero((T.year==t.year)&(abs(T.month-t.month)<=1)&(abs(T.hour-t.hour)<=3)&(T.date!=t.date)&a['own'][keep])
    assert len(ix)>=4
    ref=ix[np.argsort(-a['clear'][keep[ix]])[:14]]
    corr=np.add.reduceat(X[ref]*X[k],sp,1)/(energy[ref]*energy[k])
    rho[k]=np.sort(corr,axis=0)[-3:].mean(0)
    ratio[k]=amp[k]/np.maximum(np.median(amp[ref],axis=0),1e-6)
np.savez_compressed(out/'scan.npz',h=h,u=u,npx=count[u],dist=[np.median(d.ravel()[a]) for a in parts[:len(u)]],overlap=[(L.ravel()[a]>0).mean() for a in parts[:len(u)]],ray=[np.median(z.ravel()[a]) for a in parts[:len(u)]],old=old,t=T.to_numpy(),shift=S,rho=rho,ratio=ratio,amp=amp,clear=a['clear'][keep])
print('RESULT',len(T),len(u),np.unique(labels.flat[u],return_counts=True))
