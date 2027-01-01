"""Locked historical camera transfer with explicit registration audit."""
import sys
cam=int(sys.argv[1]);yr0=int(sys.argv[2]);hh=540 if yr0==2022 else 720
site={58:"Aso",59:"Kirishima",60:"Yakushima",101:"Kuju"}[cam]
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
from scipy.ndimage import map_coordinates, uniform_filter
import cloudline as c
from cloudline import POS, POSE

out=Path('partial49')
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
with rio.open(f'gr/{site}.tif') as ds:
    idx,L,z,d=geometry(cam,ds)
    labels=ds.read(1).astype(int)
    ii,jj=np.indices(labels.shape)
    lon,lat=inv.transform(ds.transform.c+100*jj+50,ds.transform.f-100*ii-50)
dem=np.load(f'terrain/dem{cam}.npz')
Z=np.where(dem['z']==-9999,np.nan,dem['z']/10.)
Q=2**14*256
h=map_coordinates(Z,[(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*Q-int(dem['y0'])*256-.5,(lon+180)/360*Q-int(dem['x0'])*256-.5],order=1,cval=np.nan)
valid=(idx>=0)&(labels.flat[idx]>=-1)
# Retain the established slope masks and Kuju distance threshold.
safe=(L>0)&(d>=700)
if cam==101:
    yy,xx=np.indices(idx.shape)
    safe=(xx>=50)&(xx<800)&(yy<332)&((xx<561)|(xx>583))&(d>=700)
safe &= valid & (z//50==h.flat[idx]//50)
count=np.bincount(idx[safe],minlength=h.size)
u=np.flatnonzero(count>=200)
parts=[np.flatnonzero((idx==k)&safe) for k in u]
old=np.unique(L[L>0])
parts.extend(np.flatnonzero(L==k) for k in old)
al=np.concatenate(parts)
sp=np.cumsum([0]+list(map(len,parts)))[:-1]
a=np.load(c.G1(f'rd/**/{cam}.npz'))
T=pd.DatetimeIndex(a['t'])
keep=np.flatnonzero((T.month>=5)&(T.month<=10)&T.hour.isin([9,12,15]))
files={f.stem:f for f in Path('im').rglob('*.jpg')}
import requests,parkcam as pc,io,re,hashlib
from functools import lru_cache
oldtime=T[keep]
oldset=set(T.normalize())
shifts=a['shift'][keep]
@lru_cache(75)
def signal(i):
    im=c.moved(np.asarray(Image.open(files[oldtime[i].strftime('%Y%m%d%H%M')]).convert('L')),shifts[i])
    return c.hp(im.astype(np.float32)).ravel()[al]
norm=lambda x:np.sqrt(np.maximum(np.add.reduceat(x**2,sp,axis=-1),1e-6))
r=pd.read_pickle('r14/ten.pkl')
r=r[(r.cam.isin([58,59,60,101]))&r.t.dt.month.between(5,10)&(r.hid==1)][['d','seen']].drop_duplicates().sort_values('d')
dist=np.array([np.median(d.ravel()[p]) for p in parts[:len(u)]])
vis=np.interp(dist/1000,r.d,r.seen)
rows=[];log=[];count=0
anchors=sorted([k for k in files if k.startswith(c.REF[cam].replace('-',''))])
assert len(anchors)>=5
B=[np.asarray(Image.open(files[k]).convert('L')) for k in anchors]
dates=list(pd.to_datetime(anchors,format='%Y%m%d%H%M'))
sources={}
for year in [yr0]:
    assert year not in T.year
    for m in range(5,11):
        for hr in (9,12,15):
            try:urls=pc.month(cam,year,m,hr)
            except requests.RequestException:continue
            for url in urls:
                zt=re.search(r'/(\d{4})/(\d\d)/(\d\d)/\D*(\d{12})',url)
                if not zt:continue
                t=pd.to_datetime(zt[4],format='%Y%m%d%H%M')
                if (t.year,t.month,t.hour)!=(year,m,hr) or t.day not in ([2,7,12,17,22,27] if yr0==2022 else [2,12,22]) or t.normalize() in oldset:continue
                if t in sources:continue
                try:
                    reply=pc.get(url)
                    reply.raise_for_status()
                    im=Image.open(io.BytesIO(reply.content)).convert('RGB')
                    if abs(960*im.height/im.width-hh)>1:continue
                    buf=io.BytesIO()
                    im.resize((960,hh),Image.LANCZOS).save(buf,format='JPEG',quality=88)
                    buf.seek(0)
                    gray=np.asarray(Image.open(buf).convert('L'))
                except (requests.RequestException,OSError):continue
                sources[t]=(hashlib.sha256(reply.content).hexdigest(),pc.B+url)
                B.append(gray)
                dates.append(t)
        print('DATA fetched',year,m,len(sources),flush=True)
import cv2 as cv
cv.setNumThreads(1)
cv.setRNGSeed(48)
# Fit a single similarity from textured terrain, without using predicted or measured fog.
sift=cv.SIFT_create(nfeatures=2500,contrastThreshold=.018)
mask=np.uint8(safe)*255
def features(img,mask=None):
    k,v=sift.detectAndCompute(img,mask)
    return np.float32([p.pt for p in k]),v
refs=[]
for k in np.argsort(-a['clear'][keep])[:10]:
    im=c.moved(np.asarray(Image.open(files[oldtime[k].strftime('%Y%m%d%H%M')]).convert('L')),shifts[k])
    refs.append(features(im.astype('uint8'),mask))
pairs=[]
for t,im in zip(dates[len(anchors):],B[len(anchors):]):
    xy,v=features(im)
    if v is None:continue
    match={}
    for uv,w in refs:
        if w is None or len(w)<2:continue
        for p,q in cv.BFMatcher().knnMatch(v,w,k=2):
            if p.distance < .74*q.distance:
                match[p.queryIdx]=uv[p.trainIdx]
    for i,b in match.items():pairs.append([str(t),*xy[i],*b])
def stop():
    pd.DataFrame([[yr0,len(sources),0,0]],columns='year available registered retained'.split()).to_csv(out/'registration.csv',index=False)
    (out/'source.csv').write_text('t,own,dy,dx,rho,sha256,source\\n')
    (out/'fresh.csv').write_text('t,cell,obs\\n')
    sys.exit(0)
print('DATA tentative',len(pairs))
if len(pairs)<20:stop()
x=np.float32([p[1:3] for p in pairs])
y=np.float32([p[3:] for p in pairs])
# Reject zero-scale solutions before counting inliers. Retain one-to-one matches per image.
g=np.random.default_rng(48)
z=x[:,0].astype(float)+1j*x[:,1]
w=y[:,0].astype(float)+1j*y[:,1]
keys=np.unique(np.array([[p[0],round(float(p[3])),round(float(p[4]))] for p in pairs]),axis=0,return_inverse=True)[1].ravel()
p,q=g.integers(len(z),size=(2,60000))
sel=abs(z[p]-z[q])>65
p,q=p[sel],q[sel]
k=(w[p]-w[q])/(z[p]-z[q])
b=w[p]-k*z[p]
best=0
for a0,b0 in zip(k[(abs(k)>.45)&(abs(k)<2.4)],b[(abs(k)>.45)&(abs(k)<2.4)]):
    mask0=abs(z*a0+b0-w)<4
    if mask0.sum()<=best:continue
    n=len(np.unique(keys[mask0]))
    if n>best:best=n;ok=mask0
if best<20:
    print('DATA unique support',best)
    stop()
for _ in range(3):
    take=np.flatnonzero(ok)[np.unique(keys[ok],return_index=True)[1]]
    if len(take)<20:stop()
    aa,bb=np.linalg.lstsq(np.c_[z[take],np.ones(len(take))],w[take],rcond=None)[0]
    ok=abs(z*aa+bb-w)<=4
ok=np.isin(np.arange(len(z)),np.flatnonzero(ok)[np.unique(keys[ok],return_index=True)[1]])
M=np.array([[aa.real,-aa.imag,bb.real],[aa.imag,aa.real,bb.imag]])
pts=y[ok]
days=len({p[0][:10] for p,k in zip(pairs,ok) if k})
scale=np.linalg.norm(M[0,:2])
coverage=cv.warpAffine(np.ones((hh,960),'uint8'),M,(960,idx.shape[0]))[safe].mean()
record=[cam,len(sources),len(pairs),int(ok.sum()),days,np.ptp(pts[:,0]),np.ptp(pts[:,1]),scale,coverage]
print('DATA geometry',record)
pd.DataFrame([record],columns='camera photos tentative matched days span_x span_y scale coverage'.split()).to_csv(out/'geometry.csv',index=False)
if ok.sum()<20 or days<3 or np.ptp(pts[:,0])<200 or np.ptp(pts[:,1])<40 or not .45<scale<2.4 or coverage<.75:stop()
valid_warp=cv.warpAffine(np.ones((hh,960),'uint8'),M,(960,idx.shape[0]))>0
valid_warp=cv.erode(valid_warp.astype('uint8'),np.ones((17,17),'uint8'),borderValue=0)
B[len(anchors):]=[cv.warpAffine(im,M,(960,idx.shape[0]),flags=cv.INTER_CUBIC) for im in B[len(anchors):]]
D=pd.DatetimeIndex(dates)
shift,retained=c.drift(np.stack(B),D,cam)
audit=[]
for yr in [yr0]:
    own=(D.year==yr)&c.drift.flag
    valid=[i for i in retained if D[i].year==yr]
    audit.append([yr,int((D.year==yr).sum()),int(own.sum()),len(valid)])
    print('DATA registration',audit[-1])
    if own.sum()<4:continue
    full=np.logical_and.reduce([c.moved(valid_warp,shift[j])>0 for j in valid])
    keepcells=np.array([full.ravel()[p].all() for p in parts[:len(u)]])
    print("DATA full cells",sum(keepcells))
    pd.DataFrame({'cell':u[keepcells],'height':h.ravel()[u[keepcells]]}).to_csv(out/'cells.csv',index=False)
    for j in valid:
        t=D[j]
        ix=np.flatnonzero((abs(oldtime.month-t.month)<=1)&(abs(oldtime.hour-t.hour)<=3)&a['own'][keep])
        assert len(ix)>=4
        ref=ix[np.argsort(-a['clear'][keep[ix]])[:14]]
        gray=c.moved(B[j],shift[j])
        X=c.hp(gray.astype(np.float32)).ravel()[al]
        R=np.stack([signal(i) for i in ref])
        en=norm(X);er=norm(R)
        corr=np.add.reduceat(R*X,sp,axis=1)/(er*en)
        rho=np.sort(corr,axis=0)[-3:].mean(0)[:len(u)]
        amp=(en/np.maximum(np.median(er,axis=0),1e-6))[:len(u)]
        y=(-1.51-9.98*rho-1.99*np.log(np.clip(amp,.02,3))>0)*vis
        log.append([t,int(own[j]),*shift[j],float(np.median(rho)),*sources[t]])
        rows.extend([[t,cell,v] for cell,v in zip(u[keepcells],y[keepcells])])
pd.DataFrame(audit,columns='year available registered retained'.split()).to_csv(out/'registration.csv',index=False)
pd.DataFrame(log,columns='t own dy dx rho sha256 source'.split()).to_csv(out/'source.csv',index=False)
pd.DataFrame(rows,columns='t cell obs'.split()).to_csv(out/'fresh.csv',index=False)
