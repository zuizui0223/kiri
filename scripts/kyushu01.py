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
out=Path('kyushu01_out')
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
    W,H=960,(720 if n==101 else 540)
    L,z=c.patches(n,W,H)
    d=c.elevation(n,W,H)[1]
    y,x=np.nonzero(L>0)
    de,dn,yaw,pit,rol,f=POSE[n]
    u,v=(x+.5-W/2)/W,-(y+.5-H/2)/W
    co,si=np.cos(np.radians(rol)),np.sin(np.radians(rol))
    u,v=co*u-si*v,si*u+co*v
    az=np.radians(yaw+np.degrees(np.arctan2(u,f*np.cos(np.radians(pit))-v*np.sin(np.radians(pit)))))
    la,lo=POS[n]
    east,north=proj.transform(lo+(de+d[y,x]*np.sin(az))/(111320*np.cos(np.radians(la))),la+(dn+d[y,x]*np.cos(az))/111200)
    i=((T.f-north)/100).astype(int)
    j=((east-T.c)/100).astype(int)
    assert i.min()>10 and j.min()>10 and i.max()<shape[0]-10 and j.max()<shape[1]-10
    take=valid[i,j]&(z[y,x]>=600)
    return pd.DataFrame(dict(i=i[take],j=j[take],pid=L[y,x][take],z=z[y,x][take]))
D=pd.read_pickle('r14/ten.pkl')
D=D[D.cam.isin(m.KY)&D.t0.dt.month.between(5,10)&D.t0.dt.hour.isin([9,12,15])].copy()
D['hour']=D.t0.dt.hour
D['yr']=D.t0.dt.year
D['v14']=D.v11
alltiles={}
owner=np.where(valid,0,65535).astype(np.uint16)
weight=np.where(valid,0,65535).astype(np.uint16)
result=base.copy()
audit=[]

folds=[]
for n in m.KY:
    name=m.NAME[n]
    G=geometry(n)
    raw=D[D.cam==n].copy()
    G=G[G.pid.isin(raw.pid.unique())]
    U=G.groupby(['i','j']).z.median().reset_index()
    i,j=U.i.to_numpy(),U.j.to_numpy()
    assert len(i)>0 and np.all(owner[i,j]==0)
    assert np.all(valid[i,j])
    a,b=i.min()-5,j.min()-5
    sl=np.s_[a:i.max()+6,b:j.max()+6]
    mask=np.zeros(valid[sl].shape,bool)
    mask[i-a,j-b]=True
    w=np.minimum(1,distance_transform_edt(mask)[i-a,j-b]/2)
    owner[i,j]=n
    weight[i,j]=np.rint(w*10000).astype('uint16')
    P=base[:,i,j]*.0001
    # One image pixel, one vote within its patch.
    ids,idx=np.unique(G.pid,return_inverse=True)
    lookup=pd.MultiIndex.from_frame(U[['i','j']]).get_indexer(pd.MultiIndex.from_frame(G[['i','j']]))
    assert lookup.min()>=0
    def extract(V):
        return pd.DataFrame(dict(pid=np.tile(ids,3),hour=np.repeat([9,12,15],len(ids)),value=np.concatenate([np.bincount(idx,weights=row[lookup])/np.bincount(idx) for row in V])))
    data=raw.drop(columns='v11').merge(extract(P),on=['pid','hour'],validate='m:1').rename(columns={'value':'v11'})
    assert data.yr.nunique()>=2
    def apply(F):
        h=np.clip(U.z.to_numpy(),*F['r'])
        return np.array([m.si(m.lo(p)+w*m.delta(F['p'],True,hr,h,F['mid'])) for p,hr in zip(P,[9,12,15])])
    tests=[]
    for yr in sorted(data.yr.unique()):
        train=data[data.yr!=yr]
        test=data[data.yr==yr]
        assert yr not in set(train.yr)
        q=extract(np.round(apply(m.fit(train)),4))
        tests.append(test.merge(q,on=['pid','hour'],validate='m:1'))
    test=pd.concat(tests)
    assert len(test)==len(data)
    for yr,g in [('all',test)]+list(test.groupby('yr')):
        for hr,k in [(0,g)]+list(g.groupby('hour')):
            p=k.groupby(['hour','h'])[['seen','v11','value']].mean()
            err=100*p[['v11','value']].sub(p.seen,axis=0).abs().mean()
            folds.append(dict(site=name,year=yr,hour=hr,photos=k.t.nunique(),base=err.v11,tile=err.value,gain=err.v11-err.value))
    F=m.fit(data)
    v=np.rint(apply(F)*10000).astype(np.uint16)
    result[:,i,j]=v
    tile=base[(slice(None),)+sl].copy()
    tile[:,i-a,j-b]=v
    tr=T*rio.Affine.translation(b,a)
    save(out/(name+'.tif'),tile,tr)
    alltiles[name]=(sl,tr)
    audit.append(dict(site=name,id=n,cells=len(i),edge=int((w<1).sum()),photos=data.t.nunique(),patches=data.pid.nunique(),total_patches=raw.pid.nunique(),height_min=F['r'][0],height_max=F['r'][1],max_change_pp=np.max(abs(v*.01-P*100))))
    print('DATA',audit[-1],flush=True)
pd.DataFrame(audit).to_csv(report/'coverage.csv',index=False)
C=pd.DataFrame(folds)
C.to_csv(report/'scores.csv',index=False)
print('RESULT',C[(C.year=='all')].to_string(index=False))
save(out/'Kyushu.tif',result,T)
save(out/'support.tif',np.stack([owner,weight]),T,('camera ID, zero = v1.1','correction weight x 10000'),False)
assert np.array_equal(result[:,owner==0],base[:,owner==0])
assert np.array_equal(result==65535,base==65535)
assert np.all(result[:,valid]<=10000)
with rio.open(out/'Kyushu.tif') as mosaic:
    for name,(sl,tr) in alltiles.items():
        with rio.open(out/(name+'.tif')) as src:
            assert src.transform.almost_equals(tr)
            assert np.array_equal(src.read(),mosaic.read(window=((sl[0].start,sl[0].stop),(sl[1].start,sl[1].stop))))
            assert np.all(owner[sl][[0,-1],:]==0) and np.all(owner[sl][:,[0,-1]]==0)
print('RESULT mosaic verified',np.sum(valid),np.sum((owner>0)&valid))
import shutil
for f in report.glob('*.csv'):shutil.copy(f,out)
shutil.copy('docs/kyushu01/PLAN.md',out/'README.md')

# Quick view of each 15 JST tile. Outline shows correction support only.
import matplotlib.pyplot as plt
fig,axes=plt.subplots(2,2,figsize=(10,9))
for ax,(name,(sl,tr)) in zip(axes.flat,alltiles.items()):
    v=result[2][sl]
    support=(owner[sl]>0)&(owner[sl]<65535)
    ax.set_facecolor('#e8edf1')
    im=ax.imshow(np.ma.masked_equal(v,65535)*.01,vmin=0,vmax=55,cmap='viridis',interpolation='nearest')
    ax.contour(support.astype(int),levels=[.5],colors=['#ff9830'],linewidths=1.15)
    ax.set_title(name+'   /   '+str(int(support.sum()))+' cells',loc='left',fontsize=12)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():spine.set_visible(False)
    ax.plot([1,11],[len(v)-2]*2,color='#152938',lw=3)
fig.subplots_adjust(left=.045,right=.87,bottom=.09,top=.88,hspace=.23,wspace=.1)
fig.colorbar(im,cax=fig.add_axes([.90,.2,.015,.56]),label='Estimated fog frequency (%)',extend='max')
fig.text(.05,.954,'RealFog  /  Kyushu pilot',size=19,weight='bold')
fig.text(.05,.917,'May–October   •   15:00 JST   •   Orange outlines show the locally adjusted cells',size=11)
fig.text(.05,.035,'North up   /   Scale bars 1 km   /   100 m grid   /   Outside outlines: resampled Japan v1.1   /   Grey: no data',size=10)
fig.savefig(out/'preview.png',dpi=150)
