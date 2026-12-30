"""Humidity-conditioned Kyushu wind redistribution; observed patch support only."""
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

from scipy.special import expit
q=np.load(c.G1('m3/**/msm3.npz'))
dates=pd.DatetimeIndex(q['t'])+pd.Timedelta(hours=9)
met=[]
terms=['formation','loss','plain_lift','plain_loss']
for cam,g in X.groupby('cam'):
    F,pids=terrain(cam)
    k=list(q['name']).index(str(cam) if cam!=101 else '九重山')
    for (h,hr),b in g.groupby(['h','hour']):
        mask=(dates.year==2026)&(dates.month>=5)&(dates.month<=10)&(dates.hour==hr)
        a=q['x'][mask,k].astype(float)
        s=q['s'][mask,k].astype(float)
        def interp(v):
            out=[]
            for z,x in zip(10*a[:,2],a[:,v]):
                ok=np.isfinite(z+x)
                out.append(np.interp(h,z[ok],x[ok],left=np.nan,right=np.nan) if ok.sum()>3 else np.nan)
            return np.array(out)
        rh,u,v=map(interp,[0,4,5])
        T0=s[:,0]
        gamma=np.log(np.clip(s[:,1],1,100)/100)+17.625*T0/(243.04+T0)
        lcl=q['zs'][k]+125*(T0-243.04*gamma/(17.625-gamma))
        ok=np.isfinite(rh+u+v+lcl)
        assert ok.sum()>=150
        rh,u,v,lcl=[z[ok] for z in (rh,u,v,lcl)]
        speed=np.hypot(u,v)
        sector=np.rint(np.arctan2(v,u)*8/np.pi).astype(int)%16
        wet=expit((rh-90)/4)*expit((h-lcl)/100)
        dry=expit((80-rh)/5)*expit((lcl-h)/100)
        met.append([cam,h,hr,len(speed),rh.mean(),lcl.mean(),wet.mean(),dry.mean(),speed.mean()])
        idx=pids.get_indexer(b.pid)
        assert min(idx)>=0
        lift,bar,val=F[:,idx].transpose(2,0,1)
        access=np.exp(-4*bar)
        vent=access*np.exp(-4*val)
        for name,field,weight in zip(terms,[lift*access,-vent,lift*access,-vent],[wet,dry,1,1]):
            W=np.bincount(sector,weights=speed*weight,minlength=16)/len(speed)
            X.loc[b.index,name]=W@field
pd.DataFrame(met,columns=['cam','h','hour','n','rh','lcl','wet','dry','speed']).to_csv(out/'weather.csv',index=False)
keys=['cam','h','hour']
def center_local(X,x):
    return x-x.groupby([X[k] for k in keys]).transform("mean")
def preserve(base,score):
    lo,hi=-max(score)-1,1-min(score)
    for _ in range(60):
        t=(lo+hi)/2
        if np.clip(score+t,0,1).mean()<base.mean():lo=t
        else:hi=t
    return np.clip(score+t,0,1)


variants={'both':terms[:2],'wet_only':terms[:1],'dry_only':terms[1:2],'ungated':terms[2:]}

def evaluate(X,P,J,out26,matched):
    A=center_local(X, X[terms])
    Y=center_local(X, X.seen-X.v11)
    coefs=[]
    for label,features in variants.items():
        for cam in X.cam.unique():
            train=(X.cam!=cam)&(X.groupby(keys).pid.transform("size")>1)
            T=X[train]
            weights=1/T.groupby("cam").cam.transform("size")
            weights=weights/weights.mean()
            sd=np.sqrt(np.average(A.loc[train,features]**2,weights=weights,axis=0))
            model=Ridge(alpha=10,fit_intercept=False,positive=True,tol=1e-10).fit(A.loc[train,features]/sd,Y[train],sample_weight=weights)
            coefs.append(dict(model=label,excluded=cam,**dict(zip(features,model.coef_/sd))))
            for _,g in X[X.cam==cam].groupby(keys):
                raw=g.v11.values+model.predict(A.loc[g.index,features]/sd)
                X.loc[g.index,label]=preserve(g.v11.values,raw)
        error=abs(X.groupby(keys)[label].mean()-X.groupby(keys).v11.mean()).max()
        assert error<1e-10 and X[label].between(0,1).all()
        print("DATA",label,"max mean drift",error)
    pd.DataFrame(coefs).to_csv(out26/"coefficients.csv",index=False)
    X.to_csv(out26/"predictions.csv",index=False)
    X.groupby(keys)[["v11",*variants]].mean().to_csv(out26/"means.csv")
    pairs26=[]
    for site,g in X.groupby("site"):
        raw=J[J.cam==g.cam.iloc[0]].pivot_table(index="t0",columns="pid",values="seen")
        for i,p in P[P.site==site].iterrows():
            y=raw[[p.a,p.b]].dropna()
            days=y.index.normalize().nunique()
            if not matched:assert days==p.days and abs((y[p.a]-y[p.b]).mean()-p.obs)<1e-6
            if days<30:continue
            delta=(y[p.a]-y[p.b]).mean()
            if abs(delta)<1e-10:continue
            P.loc[i,"obs"]=delta
            P.loc[i,"days"]=days
            pairs26.append(i)
            for label in ["v11",*variants]:
                v=g.pivot(index="hour",columns="pid",values=label)
                d=(v[p.a]-v[p.b]).reindex(y.index.hour).mean()
                
                P.loc[i,label+"_diff"]=d
                P.loc[i,label]=.5 if abs(d)<1e-10 else float(d*delta>0)
    P=P.loc[pairs26]
    if not matched:assert len(P)==31
    P.to_csv(out26/"pairs.csv",index=False)
    rows=[]
    for limit in (0,.5):
        for name,g in X[X.purity>=limit].groupby("site"):
            p=P[(P.site==name)&(P.purity>=limit)]
            for label in ["v11",*variants]:
                rows.append(dict(site=name,purity=limit,model=label,n=len(p),mae=100*(g[label]-g.seen).abs().mean(),rank=p[label].mean(),score=p[label].sum(),gap_mae=100*(p[label+"_diff"]-p.obs).abs().mean()))
    R=pd.DataFrame(rows)
    R.to_csv(out26/"scores.csv",index=False)
    print("RESULT",R.groupby(["purity","model"])[["mae","rank","gap_mae"]].mean().to_string())
    
    
evaluate(X.copy(),P.copy(),M,out,False)
# Period-matched diagnostic: use only 2026 labels also in training.
J=M[M.t0.dt.year==2026].copy()
J=J[J.cam.isin(X.cam)]
print('DATA 2026',J.groupby('cam').t0.nunique().to_dict())
out26=out/'sameyear'
out26.mkdir(exist_ok=True)
X=X[X.cam.isin(J.cam.unique())].copy()
X["seen"]=J.groupby(["cam","pid","h","hour"]).seen.mean().reindex(pd.MultiIndex.from_frame(X[["cam","pid","h","hour"]])).values
assert X.seen.notna().all() and X.cam.nunique()==3
evaluate(X.copy(),P.copy(),J,out26,True)
