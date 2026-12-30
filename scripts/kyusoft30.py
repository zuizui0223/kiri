"""Terrain first HDBSCAN Kyushu wind redistribution; observed patch support only."""
import math
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio
from rasterio.transform import from_origin
from rasterio.warp import reproject,Resampling
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt
import cloudline as c, realfog11 as m
from cloudline import POSE,POS
out=Path('soft30')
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
def grid_features(n):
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

    from global_land_mask import globe
    import hdbscan
    from scipy.special import expit
    ok=np.isfinite(z)&(z>=600)
    i0,j0=np.nonzero(ok)
    h=(z[ok]//50)*50+25
    ms=np.load(c.G1('m3/**/msm3.npz'))
    dates=pd.DatetimeIndex(ms['t'])+pd.Timedelta(hours=9)
    k=list(ms['name']).index('九重山' if n==101 else str(n))
    decks=pd.read_csv('docs/kyumarine27/layers.csv',parse_dates=['jst'])
    decks=decks[decks.cam==n]
    times=pd.DatetimeIndex(decks.jst.unique()).sort_values()
    assert len(times)==552 and dates.get_indexer(times).min()>=0
    met=ms['x'][dates.get_indexer(times),k].astype(float)
    flux=decks.groupby('jst')[['ivt_e','ivt_n']].first().loc[times].values
    raincloud=decks.dropna(subset=['base_m'])
    weights=np.zeros((len(h),16,3),np.float32)
    immersion=np.zeros(len(h))
    for level in np.unique(h):
        u,v=[np.array([np.interp(level,t[2]*10,t[l]) for t in met]) for l in [4,5]]
        s=np.hypot(u,v)
        sector=np.rint(np.arctan2(v,u)*8/np.pi).astype(int)%16
        ivt=np.maximum(0,(flux[:,0]*u+flux[:,1]*v)/np.maximum(.01,s))
        layer=(expit((level-raincloud.base_m)/75)*expit((raincloud.top_m-level)/75)).groupby(raincloud.jst).max().reindex(times,fill_value=0).values
        immersion[h==level]=layer.mean()
        for l,w in enumerate([s,s*layer,ivt*layer]):
            weights[h==level,:,l]=np.bincount(sector,weights=w,minlength=16)/552
    sums=np.zeros((len(h),4))
    edges=np.zeros(len(h))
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
            edges[:]+=~np.isfinite(values).any(axis=0)
            values=np.nan_to_num(values)
            return np.maximum(0,np.nanmax(values,axis=0))
        barrier=horizon(e,north)
        valley=np.minimum(horizon(-north,e),horizon(north,-e))

        fetch=np.zeros(len(h))
        for r in range(2,201,4):
            fetch+=4*globe.is_ocean(lat[ok]-r*north/111.2,lon[ok]-r*e/(111.32*np.cos(np.radians(lat[ok]))))
        w=weights[:,sector]
        access=np.exp(-4*barrier)
        sums[:,0]+=w[:,0]*barrier
        sums[:,1]+=w[:,0]*valley
        sums[:,2]+=w[:,1]*lift*access
        sums[:,3]+=w[:,2]*access*(1-np.exp(-fetch/80))
    values=np.c_[-gy[ok],gx[ok],(Z-smooth(6))[ok],sums,immersion]
    B=StandardScaler().fit_transform(values)
    H=hdbscan.HDBSCAN(min_cluster_size=100,min_samples=15,algorithm='boruvka_kdtree',core_dist_n_jobs=1).fit(B)
    labels=H.labels_
    ncl=int(labels.max()+1)
    strength=H.probabilities_
    print("DATA grid",n,len(h),ncl,(labels>=0).sum(),flush=True)
    # Soft memberships from distances to the nearest dense core of each cluster.
    from scipy.spatial import cKDTree
    core=np.stack([cKDTree(B[(labels==k)&(strength>=np.quantile(strength[labels==k],.75))]).query(B)[0] for k in range(ncl)],axis=1)
    soft=(.25+core**2)**-1
    soft/=soft.sum(1,keepdims=True)
    # Project each photographed area onto the pre-existing map.
    lookup=np.full(ok.shape,-1)
    lookup[ok]=np.arange(len(h))
    G=geometry(n)
    G['idx']=lookup[G.i.values-a,G.j.values-b]
    R=np.zeros((len(F),ncl))
    counts=np.zeros(len(F))
    observed=np.zeros(len(h))
    for j,pid in enumerate(F.index):
        idx=G.loc[G.pid==pid,'idx'].values
        keep=idx[idx>=0]
        counts[j]=len(keep)/len(idx)
        observed[keep]=1
        ix=keep[labels[keep]>=0]
        if len(keep):R[j]=soft[keep].mean(0)
    coverage.append([site,len(h),ncl,(labels>=0).sum(),(R.sum(0)>0).sum(),(R.sum(1)>0).sum(),int(observed.sum()),int((edges>0).sum())])
    return soft,R,counts,labels,strength,observed,ok,a,b,h,edges

def export(n,delta,support):
    band=soft@support
    change=.5*(soft@delta)
    keep=band>0
    for l in np.unique(levels):
        ix=keep&(levels==l)
        if ix.any():change[ix]-=change[ix].mean()
        assert abs(change[levels==l].mean())<1e-10
    with rio.open(out/(site+'.tif'),'w',driver='GTiff',crs='EPSG:32652',transform=T*rio.Affine.translation(b0grid,a0grid),height=ok.shape[0],width=ok.shape[1],count=6,dtype='float32',nodata=-9999,compress='deflate') as ds:
        for k,(desc,vv) in enumerate(zip(['cluster -1 noise','membership strength','photo footprint','training weight','diagnostic anomaly pp','missing horizon rays'],[labels,strength,observed,band,100*change,edges]),1):
            d=np.full(ok.shape,-9999,dtype='float32')
            d[ok]=vv
            ds.write(d,k)
            ds.set_band_description(k,desc)
coverage=[]
X=pd.read_csv('docs/kyumarine27/predictions.csv')
P=pd.read_csv('docs/kyumarine27/pairs.csv')
terrain=pd.read_csv('docs/kyushu02/patch.csv')
X=X.merge(terrain[['cam','pid','hour','unit','north','east','steep','rel']],on=['cam','pid','hour'],validate='1:1')
M=pd.read_pickle(next(Path('r14').rglob('ten.pkl')))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])]
M=M.assign(hour=M.t0.dt.hour)
assert len(X)==330 and len(P)==31
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
wind=pd.read_csv('docs/kyuwind23/predictions.csv')
X=X.merge(wind[['cam','pid','hour','lift','barrier','valley']],on=['cam','pid','hour'],validate='1:1')
scores=[]; rows=[]; pairs=[]; clusters=[]
for site,g in X.groupby('site'):
    cam=g.cam.iloc[0]
    g=g.sort_values(['h','pid','hour']).reset_index(drop=True)
    obs=M[M.cam==cam].copy()
    years=sorted(obs.t0.dt.year.unique())
    Y={}; W={}
    for y in years:
        d=obs[obs.t0.dt.year==y]
        Y[y]=d.groupby(['pid','hour']).seen.mean().reindex(pd.MultiIndex.from_frame(g[['pid','hour']])).to_numpy()
        assert np.isfinite(Y[y]).all()
        W[y]=d.drop_duplicates('t0').t0.dt.hour.value_counts(normalize=True).reindex([9,12,15]).values
        assert d.groupby('t0').pid.nunique().eq(g.pid.nunique()).all()
    groups=list(g.groupby(['h','hour']).indices.values())
    A=np.eye(len(g))
    for ix in groups:A[np.ix_(ix,ix)]-=1/len(ix)
    v=g.v11.values
    pp=P[P.site==site]
    ia=np.stack([np.flatnonzero(g.pid==a) for a in pp.a])
    ib=np.stack([np.flatnonzero(g.pid==b) for b in pp.b])
    assert np.array_equal(g.h.values[ia],g.h.values[ib])
    def contrast(z,y):return (z[ia]-z[ib])@W[y]
    def bound(x):
        x=x.copy()
        for idx in groups:
            if x[idx].min()>=0 and x[idx].max()<=1:continue
            lo,hi=-3,3
            for _ in range(50):
                mid=(lo+hi)/2
                if np.clip(x[idx]+mid,0,1).mean()<v[idx].mean():lo=mid
                else:hi=mid
            x[idx]=np.clip(x[idx]+mid,0,1)
        assert max(abs((x[i]-v[i]).mean()) for i in groups)<1e-10
        return x

    features=['north','east','rel','lift','barrier','valley']
    F=g.groupby('pid')[features].mean()

    soft,R,cov,labels,strength,observed,ok,a0grid,b0grid,levels,edges=grid_features(cam)
    ids=F.index.get_indexer(g.pid)
    unit=g.unit.to_numpy()
    clusters.append(pd.DataFrame(dict(site=site,pid=F.index,coverage=cov,assigned=R.sum(1))))
    for test in years:
        train=[a for a in years if a!=test]
        r=np.mean([Y[y] for y in train],axis=0)-v
        local=bound(v+.5*pd.Series(A@r).groupby(g.pid).transform('mean').to_numpy())
        cache={}
        def predict(excluded):
            excluded=tuple(sorted(excluded))
            if excluded in cache:return cache[excluded]
            keep=~np.isin(unit,excluded)
            # Reference levels computed strictly among retained units.
            adj=np.full(len(v),np.nan)
            for ix in groups:
                i=ix[keep[ix]]
                if len(i)>=2:adj[i]=r[i]-r[i].mean()
            vals=pd.Series(adj).groupby(g.pid).mean().reindex(F.index).values
            good=np.flatnonzero(np.isfinite(vals))

            mass=R[good].sum(0)
            coeff=(R[good].T@vals[good])/np.maximum(mass,1)
            if not excluded and test==max(years):export(cam,coeff,mass)
            x=(R@coeff)[ids]
            for ix in groups:
                i=ix[R.sum(1)[ids[ix]]>0]
                if len(i):x[i]-=x[i].mean()
            pred={'v11':v,'grid':bound(v+.5*x)}
            if not excluded:pred['local50']=local
            cache[excluded]=pred
            return pred
        for mode in ['year','year_unit']:
            hide=mode=='year_unit'
            models=list(predict(set()))[:2 if hide else 3]
            for label in models:
                z=np.empty(len(v))
                for u in np.unique(unit):
                    take=unit==u
                    z[take]=predict({u} if hide else set())[label][take]
                for i in range(len(v)):
                    rows.append([site,test,mode,label,g.pid.iloc[i],g.hour.iloc[i],g.h.iloc[i],Y[test][i],z[i]])
                truth=contrast(Y[test],test)
                hits=[]; gaps=[]
                for i,(a,b0) in enumerate(zip(ia,ib)):
                    omit={unit[a[0]],unit[b0[0]]} if hide else set()
                    q=predict(omit)[label]
                    diff=(q[a]-q[b0])@W[test]
                    hit=np.nan if abs(truth[i])<1e-10 else .5 if abs(diff)<1e-10 else float(diff*truth[i]>0)
                    hits.append(hit);gaps.append(abs(diff-truth[i]))
                    pairs.append([site,test,mode,label,g.pid.iloc[a[0]],g.pid.iloc[b0[0]],truth[i],diff,hit])
                scores.append([site,test,test==max(years),mode,label,100*abs(z-Y[test]).mean(),np.nanmean(hits),100*np.mean(gaps),np.nansum(hits),np.isfinite(hits).sum()])
S=pd.DataFrame(scores,columns=['site','year','latest','mode','model','mae','rank','gap','hits','n'])
S.to_csv(out/'scores.csv',index=False)
pd.concat(clusters).to_csv(out/'clusters.csv',index=False)
pd.DataFrame(rows,columns=['site','year','mode','model','pid','hour','h','obs','pred']).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(pairs,columns=['site','year','mode','model','a','b','obs','pred','hit']).to_csv(out/'pairs.csv',index=False)
for title,t in [('all',S),('latest',S[S.latest])]:
    a=t.groupby(['site','mode','model'])[['mae','rank','gap']].mean().reset_index()
    a.to_csv(out/(title+'.csv'),index=False)
    print(title,a.groupby(['mode','model']).mean(numeric_only=True).to_string())

pd.DataFrame(coverage,columns=['site','pixels','clusters','assigned','touched_clusters','touched_patches','footprint','edge']).to_csv(out/'coverage.csv',index=False)
