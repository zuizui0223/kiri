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
out=Path('kyushu02_out')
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
M=pd.read_pickle('r14/ten.pkl')
O=pd.read_pickle('aso/rows1058.pkl')
O['cam']=1058
M=pd.concat([M[M.cam.isin(m.KY)],O],ignore_index=True)
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])].copy()
M['hour']=M.t0.dt.hour
patch=[]
foot={}
geo={}
obs=[]
meta=[]
for cam in [*m.KY,1058]:
    n=58 if cam==1058 else cam
    if n not in geo:geo[n]=terrain(n)
    raw=M[M.cam==cam]
    G=geometry(cam).merge(geo[n],on=['i','j'],validate='m:1')
    G=G[G.pid.isin(raw.pid)]
    for pid,g in G.groupby('pid'):
        i,j=g.i.to_numpy(),g.j.to_numpy()
        foot[cam,pid]=set(zip(i,j))
        u=g.unit.value_counts(normalize=True)
        for hr in [9,12,15]:
            patch.append(dict(cam=cam,pid=pid,hour=hr,unit=u.index[0],purity=u.iloc[0],row=i.mean(),col=j.mean(),baseline=base[hr//3-3,i,j].mean()/10000,**g[['north','east','steep','rel']].mean().to_dict()))
    meta.append(dict(cam=cam,photos=raw.t.nunique(),patches=raw.pid.nunique(),mapped=G.pid.nunique(),units=G.unit.nunique(),terrain_units=geo[n].unit.nunique()))
    print('DATA',meta[-1])
F=pd.DataFrame(patch)
X=M.groupby(['cam','pid','h','hour']).seen.mean().reset_index().merge(F,on=['cam','pid','hour'],validate='1:1')
X['mountain']=X.cam.replace({1058:58})
X['am']=(X.hour==9).astype(float)
X['pm']=(X.hour==15).astype(float)
X['sun']=X.east*(12-X.hour)/3
X['height']=X.h/1000
for n in m.KY:
    tr=X[(X.mountain!=n)&(X.cam!=1058)]
    te=X[X.mountain==n]
    assert not set(te.mountain)&set(tr.mountain)
    w=1/tr.groupby('mountain').pid.transform('size')
    w=w/w.mean()
    for name,cols in [('simple',['height','am','pm']),('slope',['height','am','pm','north','east','steep','rel','sun'])]:
        center=tr[cols].mean()
        sd=tr[cols].std().clip(lower=.0001)
        model=Ridge(alpha=10).fit((tr[cols]-center)/sd,tr.seen-tr.baseline,sample_weight=w)
        X.loc[te.index,name]=np.clip(te.baseline+model.predict((te[cols]-center)/sd),0,1)
models=['baseline','simple','slope']
assert np.isfinite(X[models]).all().all()
X.to_csv(out/'patch.csv',index=False)
pd.DataFrame(meta).to_csv(out/'coverage.csv',index=False)
pairs=[]
rows=[]
for cam,g in X.groupby('cam'):
    site=m.NAME[cam] if cam!=1058 else 'AsoOld'
    raw=M[M.cam==cam].pivot_table(index='t',columns='pid',values='seen')
    raw.columns=raw.columns.astype(int)
    for h,v in g.groupby('h'):
        for a,b in combinations(v.pid.unique(),2):
            l,r=[v[v.pid==k].iloc[0] for k in [a,b]]
            dist=100*np.hypot(l.row-r.row,l.col-r.col)
            if l.unit==r.unit or dist<100 or foot[cam,a]&foot[cam,b]:continue
            y=raw[[a,b]].dropna()
            if len(y)<30:continue
            diff=(y[a]-y[b]).mean()
            if abs(diff)<1e-10:continue
            z=v.pivot(index='hour',columns='pid',values=models)
            hh=pd.Series(y.index.hour).value_counts(normalize=True)
            rec=dict(site=site,h=h,a=a,b=b,dist=dist,n=len(y),purity=min(l.purity,r.purity),observed=diff)
            for k in models:
                q=((z[k][a]-z[k][b]).reindex(hh.index)*hh).sum(skipna=False)
                assert np.isfinite(q)
                rec[k]=.5 if abs(q)<1e-10 else float(q*diff>0)
                rec[k+'_difference']=q
            pairs.append(rec)
    for strict in [0,1]:
        p=[x for x in pairs if x['site']==site and x['purity']>=.5*strict]
        d=g[g.purity>=.5*strict]
        row=dict(site=site,strict=strict,patches=d.pid.nunique(),pairs=len(p))
        for k in models:
            row[k+'_mae']=100*(d[k]-d.seen).abs().mean()
            row[k+'_rank']=np.mean([x[k] for x in p]) if p else np.nan
        row['both']=bool(row['slope_mae']<row['baseline_mae'] and row['slope_rank']>row['baseline_rank']) if p else None
        rows.append(row)
pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)
pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
print('RESULT',pd.DataFrame(rows).to_string())

# Extra observations: winter cameras and an independent sensor, separate from fitting.
C=pd.read_csv('data/camera_labels_202612.csv')
C=C[C.volcano.isin(['九重山','阿蘇山','霧島山'])&C.s.isin([0,1,2])].copy()
C['day']=C.time_jst.str[:10]
C['hidden']=C.s>0
C.groupby(['volcano','camera','site']).agg(images=('s','size'),days=('day','nunique'),obscured=('hidden','mean')).to_csv(out/'winter.csv')
st=pd.read_pickle(c.G1('ps/**/st.pkl'))
st=st[st.s.astype(str).str.startswith('47821')].iloc[0]
station=[]
for yr in range(2005,2015):
    g=isd((yr,'47821099999'))
    if g is None:continue
    g=g.dropna(subset=['vis']).drop_duplicates('t')
    j=g.t+pd.Timedelta('9h')
    for hr in [9,12,15]:
        v=g.loc[j.dt.month.between(5,10)&(j.dt.hour==hr),'vis']
        if len(v):
            x,y=proj.transform(float(st.lon),float(st.lat))
            i,jj=int((T.f-y)/100),int((x-T.c)/100)
            p=base[hr//3-3,i,jj]
            station.append(dict(year=yr,hour=hr,n=len(v),fog=(v<1000).sum(),v11=p/10000 if p<=10000 else np.nan))
pd.DataFrame(station).to_csv(out/'visibility.csv',index=False)
A=pd.read_pickle('aso/aso.pkl')
A=A[A.warm&A.hr.isin([9,12,15])]
A.groupby('hr').agg(count=('fog','size'),fog=('fog','mean'),slope=('seen','mean')).to_csv(out/'matched_station.csv')
print('RESULT extra',len(C),len(station),len(A))
