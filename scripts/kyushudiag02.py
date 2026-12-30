"""Kyushu pilot: independent local tiles and common 100 m assembly."""
import math
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
import cloudline as c, realfog11 as m
from cloudline import POSE,POS
out=Path('diagnosis')
out.mkdir(exist_ok=True)
report=Path('report')
report.mkdir(exist_ok=True)
proj=Transformer.from_crs(4326,32652,always_xy=True)
# Kyushu main island and Yakushima, UTM zone 52N
T=from_origin(440000,3780000,100,100)
shape=(4700,3900)
src=next(Path('v11').rglob('*_fog_by_hour_may-oct.tif'))
base=np.full((3,*shape),65535,np.uint16)
with rio.open(src) as f:
    print('DATA',f.descriptions,f.scales)
    assert np.allclose(f.scales,1e-4)
    for i in range(3):
        reproject(rio.band(f,4+i),base[i],src_nodata=65535,dst_transform=T,dst_crs='EPSG:32652',dst_nodata=65535,resampling=Resampling.nearest)
valid=base[0]!=65535
assert np.all((base!=65535)==valid[None]) and base[:,valid].max()<=10000
def save(path,data,tr,desc=('09 JST','12 JST','15 JST'),prob=True):
    with rio.open(path,'w',driver='GTiff',width=data.shape[2],height=data.shape[1],count=len(data),transform=tr,crs='EPSG:32652',nodata=65535,dtype='uint16',compress='deflate',predictor=2,tiled=True) as f:
        f.write(data)
        if prob:f.scales=[1e-4]*len(data)
        for i,d in enumerate(desc,1):f.set_band_description(i,d)
        f.update_tags(status='Research pilot, May-Oct',source='RealFog Japan v1.1 + MOE camera and GSI terrain')
def geometry(n):
    # Invert the cloudline camera projection. Distances already include curvature.
    W,H=960,(720 if n in (101,1058) else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero(L>0)
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[58 if n==1058 else n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)
    i=((T.f-north)/100).astype(int)
    j=((east-T.c)/100).astype(int)
    assert i.min()>10 and j.min()>10 and i.max()<shape[0]-10 and j.max()<shape[1]-10
    take=valid[i,j]&(z[y,x]>=600)
    return pd.DataFrame(dict(i=i[take],j=j[take],pid=L[y,x][take],z=z[y,x][take]))

from scipy.ndimage import map_coordinates,gaussian_filter,label
from sklearn.linear_model import Ridge
from itertools import combinations
from realfog import isd
inv=Transformer.from_crs(32652,4326,always_xy=True)
def terrain(n):
    la,lo=POS[n]
    x,y=proj.transform(lo,la)
    a,b=int((T.f-y)/100)-100,int((x-T.c)/100)-100
    i,j=np.mgrid[a:a+201,b:b+201]
    lon,lat=inv.transform(T.c+100*j+50,T.f-100*i-50)
    dem=np.load(c.G1(f'terrain/**/dem{n}.npz'))
    z=dem['z'].astype(float)/10
    z[dem['z']==-9999]=np.nan
    q=2**14*256
    z=map_coordinates(z,[(1-np.arcsinh(np.tan(np.radians(lat)))/np.pi)/2*q-int(dem['y0'])*256-.5,(lon+180)/360*q-int(dem['x0'])*256-.5],order=1,cval=np.nan)
    def smooth(sd):
        return gaussian_filter(np.nan_to_num(z),sd)/np.maximum(gaussian_filter(np.isfinite(z).astype(float),sd),1e-6)
    gy,gx=np.gradient(smooth(1),100)
    direction=np.arctan2(-gx,gy)
    aspect=np.floor(direction*4/np.pi+.5).astype(int)%8
    ok=np.isfinite(z)&(z>=600)
    unit=np.zeros(i.shape,int)
    for h in range(8):
        lab,num=label(ok&(aspect==h))
        unit[lab>0]=lab[lab>0]+unit.max()
    assert unit.max()<65535
    save(out/(m.NAME[n]+'_units.tif'),np.stack([np.where(ok,unit,65535),np.where(ok,aspect,65535)]).astype('uint16'),T*rio.Affine.translation(b,a),('connected facet','aspect 0=N clockwise 45 degrees'),False)
    return pd.DataFrame(dict(i=i[ok],j=j[ok],unit=unit[ok],east=-gx[ok],north=gy[ok],steep=np.hypot(gx,gy)[ok],rel=(smooth(1)-smooth(5))[ok]/100))

X=pd.read_csv('audit/patch.csv')
st=pd.read_pickle(c.G1('ps/**/st.pkl'))
st=st[st.s.astype(str).str.startswith('47821')].iloc[0]
x,y=proj.transform(float(st.lon),float(st.lat))
i,j=int((T.f-y)/100),int((x-T.c)/100)
A=terrain(58)
A['distance']=np.hypot(A.i-i,A.j-j)*100
v=A.loc[A.distance.idxmin()]
print('DATA',st.e,v.to_dict())
assert v.distance<=200
vis=pd.read_csv('audit/visibility.csv')
cols=['height','am','pm','north','east','steep','rel','sun']
tr=X[~X.cam.isin([58,1058])]
w=1/tr.groupby('mountain').pid.transform('size')
mean=tr[cols].mean()
sd=tr[cols].std().clip(lower=.0001)
model=Ridge(alpha=10).fit((tr[cols]-mean)/sd,tr.seen-tr.baseline,sample_weight=w/w.mean())
assert np.allclose(X.loc[X.cam==58,'slope'],np.clip(X.loc[X.cam==58,'baseline']+model.predict((X.loc[X.cam==58,cols]-mean)/sd),0,1))
stat=[]
for hr,g in vis.groupby('hour'):
    p=g.v11.mean()
    q=pd.DataFrame([[float(st.e)/1000,int(hr==9),int(hr==15),v.north,v.east,v.steep,v.rel,v.east*(12-hr)/3]],columns=cols)
    pred=np.clip(p+model.predict((q-mean)/sd)[0],0,1)
    stat.append(dict(hour=hr,n=g.n.sum(),seen=g.fog.sum()/g.n.sum(),baseline=p,slope=pred,dist_m=v.distance))
pd.DataFrame(stat).to_csv(out/'station.csv',index=False)
# Keep V1.1 means for each camera, height band and hour. Single common scale per height band.
X['centered']=np.nan
for _,q in X.groupby(['cam','h']):
    mu=q.groupby('hour').baseline.transform('mean')
    d=q.slope-q.groupby('hour').slope.transform('mean')
    scale=np.where(d>0,(1-mu)/d.clip(lower=1e-12),mu/(-d).clip(lower=1e-12)).min()
    X.loc[q.index,'centered']=mu+min(scale,1)*d
assert X.centered.between(-1e-10,1+1e-10).all()
assert (X.centered-X.baseline).groupby([X.cam,X.h,X.hour]).mean().abs().max()<1e-10
M=pd.concat([pd.read_pickle('r14/ten.pkl'),pd.read_pickle('aso/rows1058.pkl').assign(cam=1058)])
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])]
P=pd.read_csv('audit/pairs.csv')
rows=[]
for cam,g in X.groupby('cam'):
    site=m.NAME[cam] if cam!=1058 else 'AsoOld'
    raw=M[M.cam==cam].pivot_table(index='t',columns='pid',values='seen')
    pairs=P[P.site==site]
    scores=[]
    for x in pairs.itertuples():
        a,b=x.a,x.b
        y=raw[[a,b]].dropna()
        assert len(y)==x.n
        hh=pd.Series(y.index.hour).value_counts(normalize=True)
        z=g.pivot(index='hour',columns='pid',values='centered')
        diff=((z[a]-z[b]).reindex(hh.index)*hh).sum(skipna=False)
        assert np.isfinite(diff)
        scores.append(.5 if abs(diff)<1e-10 else float(diff*x.observed>0))
    rows.append(dict(site=site,n=len(scores),base_mae=100*(g.baseline-g.seen).abs().mean(),centered_mae=100*(g.centered-g.seen).abs().mean(),base_rank=pairs.baseline.mean(),centered_rank=np.mean(scores)))
pd.DataFrame(rows).to_csv(out/'centered.csv',index=False)
print('RESULT',rows,stat)
