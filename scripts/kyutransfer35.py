"""Frozen Kuju-only training, no target-mountain fog labels at model fitting."""
import rasterio as rio
from rasterio.warp import reproject,Resampling
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial.distance import cdist
from pathlib import Path
import numpy as np
import pandas as pd

def features(p,valid,cam):
    z=p['h']
    def smooth(sd):
        return gaussian_filter(np.nan_to_num(z),sd)/np.maximum(gaussian_filter(np.isfinite(z).astype(float),sd),1e-6)
    gy,gx=np.gradient(smooth(1),100)

    Z=smooth(1)


    ok=valid.reshape(z.shape)
    i0,j0=np.nonzero(ok)
    h=(z[ok]//50)*50+25
    ms=np.load('m3/msm3.npz')
    dates=pd.DatetimeIndex(ms['t'])+pd.Timedelta(hours=9)
    k=list(ms['name']).index('九重山' if cam==101 else str(cam))
    times=pd.DatetimeIndex(pd.read_csv('docs/kyumarine27/layers.csv',parse_dates=['jst']).query('cam==@cam').jst.unique()).sort_values()
    assert len(times)==552 and dates.get_indexer(times).min()>=0
    met=ms['x'][dates.get_indexer(times),k].astype(float)
    print('MSM',times.min(),times.max())
    weights=np.zeros((len(h),16,3))
    for level in np.unique(h):
        rh,ue,vn=[np.array([np.interp(level,t[2]*10,t[l]) for t in met]) for l in [0,4,5]]
        assert np.isfinite([rh,ue,vn]).all()
        speed=np.hypot(ue,vn)
        sector=np.rint(np.arctan2(vn,ue)*8/np.pi).astype(int)%16
        for j,w in enumerate([speed,speed*np.clip((rh-80)/20,0,1),speed*np.clip((90-rh)/40,0,1)]):
            weights[h==level,:,j]=np.bincount(sector,weights=w,minlength=16)/len(times)
    sums=np.zeros((len(h),7))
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


        w=weights[:,sector]
        access=np.exp(-4*barrier)
        sums[:,0]+=w[:,0]*barrier
        sums[:,1]+=w[:,0]*valley
        sums[:,2]+=w[:,0]*lift*access
        sums[:,3]+=w[:,0]*access
        sums[:,4]+=w[:,1]*lift*access
        sums[:,5]+=w[:,1]*access
        sums[:,6]+=w[:,2]*access
    features=np.c_[-gy[ok],gx[ok],(Z-smooth(6))[ok],sums]
    assert np.isfinite(features).all()
    return (features-features.mean(0))/np.maximum(features.std(0),1e-8)

def reorder(base,wind,soft):
    avg=base.mean(1)
    key=np.round(wind+avg,12)
    order=np.argsort(key,axis=1,kind='stable')
    source=np.argsort(soft+avg,axis=1,kind='stable')
    row=np.arange(len(key))[:,None]
    x=base[source]+soft[row,source,None]
    k=key[row,order]
    ties=k[:,1:]==k[:,:-1]
    if ties.any():
        start=np.ones(k.shape,bool)
        start[:,1:]=~ties
        ids=np.flatnonzero(start)
        flat=x.reshape(-1,3)
        size=np.diff(np.r_[ids,len(flat)])
        means=np.add.reduceat(flat,ids,axis=0)/size[:,None]
        x=np.repeat(means,size,axis=0).reshape(x.shape)
    assert np.min(np.diff(x.mean(2),axis=1),initial=0)>=-1e-10
    out=np.empty_like(x)
    out[row,order]=x
    return out

methods=['v11','wind','soft','fusion']

out=Path('transfer35')
out.mkdir(exist_ok=True)
def grid(site):
    with rio.open(f'gr/{site}.tif') as g, rio.open(next(Path('v11').rglob('*_fog_by_hour_may-oct.tif'))) as src:
        lab=g.read(1).astype(int).ravel()
        strength=g.read(2).astype(float).ravel()
        b=np.full((3,*g.shape),65535,np.uint16)
        assert np.allclose(src.scales,.0001)
        for j in range(3):
            reproject(rio.band(src,4+j),b[j],src_nodata=65535,dst_transform=g.transform,dst_crs=g.crs,dst_nodata=65535,resampling=Resampling.nearest)
    B=b.reshape(3,-1).T*.0001
    valid=(lab>=-1)&(B<=1).all(1)
    
    return lab,B,valid
# Fit once on the source's original out-of-sample V1.1 residuals.
src=pd.read_csv('ref34/predictions.csv').query("method=='v11'").copy()
src['residual']=src.obs-src.pred
assert len(src)==436 and src.cell.nunique()==109
train=src.groupby('cell').agg({'residual':'mean','band':'first'})
lab,B,valid=grid('Kuju')
u=train.index.to_numpy()
X=features(np.load('crop32/scan.npz'),valid,101)[np.searchsorted(np.flatnonzero(valid),u)]
assert np.allclose(src.pred,B[src.cell].mean(1))
C=np.zeros((len(u),len(u)))
for ix in train.groupby('band').indices.values():
    if len(ix)>1:C[np.ix_(ix,ix)]=np.eye(len(ix))-1/len(ix)
def kernel(A,d):
    return np.exp(-.5*cdist(A[:,:d],X[:,:d],'sqeuclidean')/d)
alpha={d:.5*C@solve(C@kernel(X,d)@C+np.eye(len(u)),C@train.residual.to_numpy(),assume_a='pos') for d in [7,10]}
def predict(cam,site,p):
    lab,B,valid=grid(site)
    x=features(p,valid,cam)
    idx=np.flatnonzero(valid)
    levels=p['h'].ravel()[idx]//50*50
    base=B[idx]
    assert np.all(levels>=600)
    # Local HDBSCAN labels have no support from Kuju. As in stage 34
    # their raw cluster term is zero. Only noise gets the kernel term.
    raw=np.stack([kernel(x,d)@alpha[d] for d in (7,10)])
    raw[:,lab[idx]>=0]=0
    maps={'v11':base.copy(),'wind':base.copy(),'soft':base.copy(),'fusion':base.copy()}
    for band in np.unique(levels):
        q=np.flatnonzero(levels==band)
        b=base[q]
        delta=raw[:,q].copy()
        delta-=delta.mean(1,keepdims=True)
        for d in delta:
            margin=np.where(d>0,1-b.max(1),b.min(1))
            d*=np.min(margin[d!=0]/abs(d[d!=0]),initial=1.)
        maps['wind'][q]=b+delta[0,:,None]
        maps['soft'][q]=b+delta[1,:,None]
        maps['fusion'][q]=reorder(b,delta[:1],delta[1:])[0]
        for name,m in maps.items():
            drift=abs((m[q]-b).mean(0)).max()
            assert drift<1e-10
            audit.append([site,name,band,len(q),drift])
    for name,m in maps.items():
        assert abs((m-base).mean(0)).max()<1e-10 and m.min()>=-1e-10 and m.max()<=1+1e-10
    use=valid[p['u']]
    rows=np.searchsorted(idx,p['u'][use])
    return use,lab[idx[rows]],{k:m[rows] for k,m in maps.items()}
audit=[];scores=[];pairs=[];pred=[];coverage=[]
# Fixed observation-distance conversion, not a predictor.
a=pd.read_pickle('r14/ten.pkl')
a=a[a.cam.isin([58,59,60,101])&a.t.dt.month.between(5,10)]
r=a[a.hid==1][['d','seen']].drop_duplicates().sort_values('d')
for cam,site in [(58,'Aso'),(59,'Kirishima'),(60,'Yakushima')]:
    p=np.load('crop35/'+site+'.npz')
    use,L,maps=predict(cam,site,p)
    K=p['u']
    u=K[use]
    h=p['h'].ravel()[u]
    T=pd.DatetimeIndex(p['t'])
    ratio=np.interp(p['dist'][use]/1000,r.d,r.seen)
    rho=p['rho'][:,:len(K)][:,use]
    amp=p['ratio'][:,:len(K)][:,use]
    ok=np.isfinite(rho+amp).all(1)
    Y=(-1.51-9.98*rho-1.99*np.log(np.clip(amp,.02,3))>0)*ratio
    i,j=np.triu_indices(len(u),1)
    same=(h[i]//50==h[j]//50)
    i,j=i[same],j[same]
    dz=abs(h[i]-h[j])
    distance=100*np.hypot(u[i]//201-u[j]//201,u[i]%201-u[j]%201)
    print('DATA',site,len(T),ok.sum(),len(u),len(i),flush=True)
    assert len(u)>0
    for year in sorted(T.year.unique()):
        hrs=[ok&(T.year==year)&(T.hour==hr) for hr in [9,12,15]]
        counts=[ix.sum() for ix in hrs]
        coverage.append([site,year,(T.year==year).sum(),*counts,len(u),sum(L<0),len(i),sum(dz<=10),sum((dz<=10)&(distance>=500))])
        if min(counts)==0:continue
        obs=np.stack([Y[ix].mean(0) for ix in hrs],1)
        y=obs.mean(1)
        truth=y[i]-y[j]
        for method,z in maps.items():
            v=z.mean(1)
            diff=v[i]-v[j]
            hit=np.where(abs(truth)<1e-10,np.nan,np.where(abs(diff)<1e-10,.5,(diff*truth>0).astype(float)))
            for k,cell in enumerate(u):pred.append([site,year,method,cell,h[k],L[k],y[k],v[k]])
            for k,(l,m) in enumerate(zip(i,j)):pairs.append([site,year,method,u[l],u[m],dz[k],distance[k],truth[k],diff[k],hit[k]])
            for scope,mask in [('all',dz>=0),('strict',dz<=10),('far',(dz<=10)&(distance>=500))]:
                q=mask & np.isfinite(hit)
                ids=np.arange(len(u)) if scope=='all' else np.union1d(i[q],j[q])
                mae=100*abs(y[ids]-v[ids]).mean() if len(ids) else np.nan
                scores.append([site,year,method,scope,len(ids),q.sum(),mae,100*hit[q].mean() if q.any() else np.nan,100*abs(truth[q]-diff[q]).mean() if q.any() else np.nan])
def save(data,cols,name):
    t=pd.DataFrame(data,columns=cols.split())
    t.to_csv(out/(name+'.csv'),index=False)
    return t
save(coverage,'site year photos n9 n12 n15 cells noise pairs within10 far10','coverage')
save(audit,'site method band cells max_drift','audit')
save(pred,'site year method cell height cluster obs pred','predictions')
save(pairs,'site year method a b dz distance obs pred hit','pairs')
s=save(scores,'site year method scope cells pairs mae_pp rank_pct gap_pp','scores')
m=s.groupby(['site','scope','method'])[['mae_pp','rank_pct','gap_pp']].mean().reset_index()
assert m.site.nunique()==3
m.to_csv(out/'summary.csv',index=False)
print('RESULT',m.query("scope=='all' and method=='fusion'").to_dict('records'))
