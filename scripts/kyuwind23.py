"""Fixed-mean Kyushu wind redistribution; observed patch support only."""
import math
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
import cloudline as c, realfog11 as m
from cloudline import POSE,POS
out=Path('audit')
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



from scipy.ndimage import gaussian_filter,map_coordinates
from sklearn.linear_model import Ridge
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

    Z=smooth(1)
    G=geometry(n)
    i0,j0=G.i.values-a,G.j.values-b
    assert np.isfinite(z[i0,j0]).all()
    features=[]
    for sector in range(16):
        # wind travels east and north, positive upslope velocity
        e,north=np.cos(sector*np.pi/8),np.sin(sector*np.pi/8)
        lift=np.maximum(0,e*gx[i0,j0]-north*gy[i0,j0])
        def horizon(de, dn):
            slopes=[]
            for r in (3,6,12,20):
                coords=[i0+r*dn,j0-r*de]
                upstream=map_coordinates(Z,coords,order=1,cval=np.nan)
                support=map_coordinates(np.isfinite(z).astype(float),coords,order=1)
                slopes.append(np.where(support>.9,(upstream-Z[i0,j0])/(100*r),np.nan))
            values=np.stack(slopes)
            assert np.isfinite(values).any(axis=0).all()
            return np.maximum(0,np.nanmax(values,axis=0))
        barrier=horizon(e,north)
        valley=np.minimum(horizon(-north,e),horizon(north,-e))
        f=G.assign(lift=lift,barrier=barrier,valley=valley).groupby("pid")[cols].mean()
        features.append(f)
    return np.stack([f.values for f in features]),features[0].index

cols=["lift","barrier","valley"]
X=pd.read_csv("docs/kyurank21/predictions.csv")
P=pd.read_csv("docs/kyurank21/rank.csv")[["site","h","a","b","days","purity","obs","v11_diff","v11"]]
M=pd.read_pickle(c.G1("r14/**/ten.pkl"))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])].copy()
M["hour"]=M.t0.dt.hour
assert len(X)==330 and len(P)==31
keys=["cam","pid","h","hour"]
means=M.groupby(keys).seen.mean()
assert np.allclose(means.reindex(pd.MultiIndex.from_frame(X[keys])),X.seen,atol=1e-6)
winds=[]
for cam,g in X.groupby("cam"):
    F,pids=terrain(cam)
    for hr,b in g.groupby("hour"):
        w=M[(M.cam==cam)&(M.hour==hr)].groupby("t0")[["u","v"]].mean()
        assert np.isfinite(w.values).all()
        sector=np.rint(np.arctan2(w.v,w.u)*8/np.pi).astype(int)%16
        W=np.bincount(sector,weights=np.hypot(w.u,w.v),minlength=16)/len(w)
        winds.append([cam,hr,len(w),*W])
        idx=pids.get_indexer(b.pid)
        assert min(idx)>=0
        X.loc[b.index,cols]=np.einsum("s,spk->pk",W,F)[idx]
pd.DataFrame(winds,columns=["cam","hour","n"]+list(range(16))).to_csv(out/"wind.csv",index=False)
keys=["cam","h","hour"]
def center(x):
    return x-x.groupby([X[k] for k in keys]).transform("mean")
A=center(X[cols])
Y=center(X.seen-X.v11)
def preserve(base,score):
    lo,hi=-max(score)-1,1-min(score)
    for _ in range(60):
        t=(lo+hi)/2
        if np.clip(score+t,0,1).mean()<base.mean():lo=t
        else:hi=t
    return np.clip(score+t,0,1)

variants={"wind":cols,"no_lift":cols[1:],"no_barrier":cols[::2],"no_valley":cols[:2]}
coefs=[]
for label,features in variants.items():
    for cam in X.cam.unique():
        train=(X.cam!=cam)&(X.groupby(keys).pid.transform("size")>1)
        T=X[train]
        weights=1/T.groupby("cam").cam.transform("size")
        weights=weights/weights.mean()
        sd=np.sqrt(np.average(A.loc[train,features]**2,weights=weights,axis=0))
        model=Ridge(alpha=10,fit_intercept=False).fit(A.loc[train,features]/sd,Y[train],sample_weight=weights)
        coefs.append(dict(model=label,excluded=cam,**dict(zip(features,model.coef_/sd))))
        for _,g in X[X.cam==cam].groupby(keys):
            raw=g.v11.values+model.predict(A.loc[g.index,features]/sd)
            X.loc[g.index,label]=preserve(g.v11.values,raw)
    error=abs(X.groupby(keys)[label].mean()-X.groupby(keys).v11.mean()).max()
    assert error<1e-10 and X[label].between(0,1).all()
    print("DATA",label,"max mean drift",error)
pd.DataFrame(coefs).to_csv(out/"coefficients.csv",index=False)
X.to_csv(out/"predictions.csv",index=False)
X.groupby(keys)[["v11",*variants]].mean().to_csv(out/"means.csv")
for site,g in X.groupby("site"):
    raw=M[M.cam==g.cam.iloc[0]].pivot_table(index="t0",columns="pid",values="seen")
    for i,p in P[P.site==site].iterrows():
        y=raw[[p.a,p.b]].dropna()
        assert y.index.normalize().nunique()==p.days and abs((y[p.a]-y[p.b]).mean()-p.obs)<1e-6
        for label in ["v11",*variants]:
            v=g.pivot(index="hour",columns="pid",values=label)
            d=(v[p.a]-v[p.b]).reindex(y.index.hour).mean()
            if label=="v11":assert abs(d-p.v11_diff)<1e-8
            P.loc[i,label+"_diff"]=d
            P.loc[i,label]=.5 if abs(d)<1e-10 else float(d*p.obs>0)
P.to_csv(out/"pairs.csv",index=False)
rows=[]
for limit in (0,.5):
    for name,g in X[X.purity>=limit].groupby("site"):
        p=P[(P.site==name)&(P.purity>=limit)]
        for label in ["v11",*variants]:
            rows.append(dict(site=name,purity=limit,model=label,n=len(p),mae=100*(g[label]-g.seen).abs().mean(),rank=p[label].mean(),score=p[label].sum(),gap_mae=100*(p[label+"_diff"]-p.obs).abs().mean()))
R=pd.DataFrame(rows)
R.to_csv(out/"scores.csv",index=False)
print("RESULT",R.groupby(["purity","model"])[["mae","rank","gap_mae"]].mean().to_string())
