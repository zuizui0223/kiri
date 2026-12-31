"""Three-hour daylight state paths. No parcel tracking or nighttime interpolation."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
from pyproj import Transformer
from itertools import product
import rasterio as rio
from rasterio.warp import reproject,Resampling
out=Path('path36')
out.mkdir(exist_ok=True)

def grid(site):
    with rio.open(f'gr/{site}.tif') as g, rio.open(next(Path('v12').rglob('*_fog_by_hour_may-oct.tif'))) as src:
        lab=g.read(1).astype(int).ravel()
        strength=g.read(2).astype(float).ravel()
        b=np.full((3,*g.shape),65535,np.uint16)
        assert np.allclose(src.scales,.0001)
        for j in range(3):
            reproject(rio.band(src,4+j),b[j],src_nodata=65535,dst_transform=g.transform,dst_crs=g.crs,dst_nodata=65535,resampling=Resampling.nearest)
    B=b.reshape(3,-1).T*.0001
    valid=(lab>=-1)&(B<=1).all(1)
    
    return lab,B,valid

m=np.load('m3/msm3.npz')
mt=pd.DatetimeIndex(m['t'])+pd.Timedelta(hours=9)
S=np.load(next(Path('sat').rglob('s_2026.npz')))
st=pd.DatetimeIndex(S['t'])+pd.Timedelta(hours=9)
A=S['a']
W=pd.read_pickle(next(Path('sat').rglob('win.pkl')))
assert len(W)==A.shape[1]
print('DATA Himawari',st.hour.value_counts().sort_index().to_dict(),len(st),int((np.diff(st.as_unit('ns').asi8)==600*10**9).sum()))
xy=Transformer.from_crs(4326,32652,always_xy=True)
tree=cKDTree(np.column_stack(xy.transform(W.lo.to_numpy(),W.la.to_numpy())))
def satellite(site,u,times):
    with rio.open('gr/'+site+'.tif') as g:
        x,y=g.xy(u//201,u%201)
    dist,ix=tree.query(np.column_stack((x,y)))
    assert dist.max()<1200
    # Use only 08:00 or earlier for 09:00, never the future 10:30 scene.
    r=np.full((len(times),len(u)),np.nan)
    for hr in [9,12,15]:
        sub=np.flatnonzero(times.hour==hr)
        hh=8 if hr==9 else hr
        pool=np.flatnonzero((st.hour==hh)&(st.minute==0)&(st.month>=5)&(st.month<=10))
        if not len(pool):continue
        raw=A[pool][:,ix].astype(float)
        raw[raw>=251]=np.nan
        baseline=np.nanpercentile(raw,12,axis=0)
        lookup={st[n].date():j for j,n in enumerate(pool)}
        for l in sub:
            if times[l].date() in lookup:
                r[l]=np.clip((raw[lookup[times[l].date()]]-baseline)/50,0,2)
    return r
def weather(cam,p,u,times):
    k=list(m['name']).index(str(cam))
    t=mt.get_indexer(times)
    assert t.min()>=0
    x=m['x'][t,k].astype(float)
    surface=m['s'][t,k].astype(float)
    z=p['h']
    h=z.ravel()[u]
    Z=gaussian_filter(np.nan_to_num(z),1)/np.maximum(gaussian_filter(np.isfinite(z).astype(float),1),1e-6)
    gy,gx=np.gradient(Z,100)
    rh,U,V=[np.stack([np.interp(h,10*b[2],b[v]) for b in x]) for v in [0,4,5]]
    temp=surface[:,0]
    gam=np.log(np.clip(surface[:,1],1,100)/100)+17.625*temp/(243.04+temp)
    lcl=m['zs'][k]+125*(temp-243.04*gam/(17.625-gam))
    gap=(h[None]-lcl[:,None])/500
    speed=np.hypot(U,V)
    e,n=U/np.maximum(speed,.01),V/np.maximum(speed,.01)
    r,c=u//201,u%201
    barrier=np.maximum.reduce([np.maximum(0,(map_coordinates(Z,[r+n*j,c-e*j],order=1,mode='nearest')-Z[r,c])/(100*j)) for j in [3,6,12,20]])
    access=np.exp(-4*barrier)
    lift=np.maximum(0,U*gx[r,c]-V*gy[r,c])*access
    wet=expit((rh-90)/4)*expit(gap*5)
    dry=expit((80-rh)/5)*expit(-gap*5)
    F=np.stack([np.ones_like(rh),np.clip((rh-85)/10,-3,2),np.clip(gap,-2,2),wet*lift,-dry*speed*access/5,1-access],axis=-1)
    assert np.isfinite(F).all()
    return F
ref=pd.read_csv('ref35/predictions.csv')
cover=[];data={};outputs=[];scores=[];coef=[];events=[]

a=pd.read_pickle('r14/ten.pkl')
a=a[a.cam.isin([58,59,60,101])&a.t.dt.month.between(5,10)]
r=a[a.hid==1][['d','seen']].drop_duplicates().sort_values('d')
for cam,site in [(58,'Aso'),(59,'Kirishima'),(60,'Yakushima')]:
    p=np.load('crop35/'+site+'.npz')
    lab,B,valid=grid(site)
    use=valid[p["u"]]
    K=p['u']
    u=K[use]
    h=p['h'].ravel()[u]
    T=pd.DatetimeIndex(p['t'])
    ratio=np.interp(p['dist'][use]/1000,r.d,r.seen)
    rho=p['rho'][:,:len(K)][:,use]
    amp=p['ratio'][:,:len(K)][:,use]
    ok=np.isfinite(rho+amp).all(1)
    Y=(-1.51-9.98*rho-1.99*np.log(np.clip(amp,.02,3))>0)*ratio

    tab=ref[(ref.method=='fusion')&(ref.year==2026)&(ref.site==site)].set_index('cell')
    assert set(u)==set(tab.index)
    dates=T.floor('h')
    ids=pd.DataFrame({'date':dates.normalize(),'hour':dates.hour,'row':np.arange(len(T))})[ok&(dates.year==2026)]
    J=ids.pivot(index='date',columns='hour',values='row').reindex(columns=[9,12,15]).dropna().to_numpy(int)
    H=dates[J.ravel()]
    assert np.all(np.diff(H.as_unit('ns').asi8.reshape(-1,3),axis=1)==10800*10**9)
    sat=satellite(site,u,H)
    assert np.isfinite(sat).mean()>.3
    F=weather(cam,p,u,H)
    E=np.concatenate([F,np.nan_to_num(sat)[...,None],np.isnan(sat)[...,None]],axis=2)
    def reshape(z):
        return z.reshape(len(J),3,len(u),-1).transpose(0,2,1,3).reshape(-1,3,z.shape[-1])
    Y3=Y[J].transpose(0,2,1).reshape(-1,3)
    data[site]=(reshape(E),Y3,h,u,B[u],tab.loc[u,'pred'].to_numpy())
    cover.append([site,len(ids),len(J),len(u),len(J)*2,np.isfinite(sat).mean(),len(st),int((np.diff(st.as_unit('ns').asi8)==600*10**9).sum())])
    print('DATA',cover[-1],flush=True)

paths=np.array(list(product([0.,1.],repeat=3)))
prev=np.column_stack([np.zeros(8),paths[:,:2]])
# Branching deterministic binary state graph. Distance correction is the
# probability weight on the observed hidden path vs an all-clear path.
def empirical(Y):
    code=(Y>0).astype(int)@np.array([4,2,1])
    w=Y.max(1)
    D=np.eye(8)[code]*w[:,None]
    D[:,0]+=1-w
    assert np.allclose(D@paths,Y)
    return D
def train(fun,n,bounds):
    res=minimize(fun,np.zeros(n),method='L-BFGS-B',jac=True,bounds=bounds)
    assert res.success,res.message
    return res.x
def physical(E,truth,w,d):
    # Formation from clear and persistence from fog; no test labels for initialization.
    def objective(a):
        loss=0.
        grad=[]
        for j,b in enumerate(a.reshape(2,d)):
            total=truth@(prev==j)
            hit=truth@((prev==j)*paths)
            logit=E[:,:,:d]@b
            loss+=(w[:,None]*(total*np.logaddexp(0,logit)-hit*logit)).sum()
            grad.extend(np.einsum('nt,ntd->d',w[:,None]*(total*expit(logit)-hit),E[:,:,:d]))
        return loss+.5*a@a,np.array(grad)+a
    bounds=[(None,None)]+[(0,None)]*4+[(None,None)]
    if d==8:bounds.extend([(0,None),(None,None)])
    return train(objective,2*d,bounds*2)
def prior(E,a):
    d=len(a)//2
    f=E[:,:,:d]@a[:d]
    p=E[:,:,:d]@a[d:]
    logits=f[:,None,:]*(1-prev)+p[:,None,:]*prev
    logp=(paths*logits-np.logaddexp(0,logits)).sum(2)
    assert np.allclose(np.exp(logp).sum(1),1)
    return logp
def features(E):
    birth=(1-prev)*paths
    stay=prev*paths
    loss=prev*(1-paths)
    rh,gap,lift,dry,shelter,cloud,missing=E[:,:,1:].transpose(2,0,1)
    change=np.diff(cloud,axis=1,prepend=cloud[:,:1])
    return np.stack([rh@birth.T,lift@birth.T,shelter@stay.T,-dry@loss.T,
                     change@birth.T,-change@loss.T,cloud@stay.T,
                     missing@paths.T,np.ones_like(cloud)@stay.T],axis=2)
def maxent(logp,F,D,w):
    # Relative maximum entropy trajectory fit with a fixed Markov prior.
    def objective(a):
        z=logp+F@a
        norm=logsumexp(z,axis=1)
        P=np.exp(z-norm[:,None])
        return w@(norm-(z*D).sum(1))+.5*a@a,np.einsum('n,np,npd->d',w,P-D,F)+a
    return train(objective,F.shape[-1],[(None,None)]*F.shape[-1])
for site,(test,y,h,u,v12,m1) in data.items():
    other=[n for n in data if n!=site]
    E=np.concatenate([data[n][0] for n in other])
    D=empirical(np.concatenate([data[n][1] for n in other]))
    w=np.concatenate([np.full(len(data[n][1]),1/len(data[n][2])) for n in other])
    preds={'M0_v12':np.tile(v12,(len(y)//len(h),1)),'M1_fusion':np.tile(m1[:,None],(len(y)//len(h),3))}
    for d,model in [(6,'M2_physics'),(8,'M2_sat')]:
        a=physical(E,D,w,d)
        P=np.exp(prior(test,a))
        preds[model]=P@paths
        coef.append([site,model,*a])
    b=maxent(prior(E,a),features(E),D,w)
    logits=prior(test,a)+features(test)@b
    P=np.exp(logits-logsumexp(logits,axis=1)[:,None])
    preds['M3_maxent']=P@paths
    coef.append([site,'M3_maxent',*b])
    for label,Z in [('photo',empirical(y)),('M2_sat',np.exp(prior(test,a))),('M3_maxent',P)]:
        events.append([site,label,*[(Z@event)[:,1:].mean() for event in [(1-prev)*paths,prev*paths,prev*(1-paths)]]])
    i,j=np.triu_indices(len(u),1)
    keep=h[i]//50==h[j]//50
    i,j=i[keep],j[keep]
    obs=y.reshape(-1,len(h),3).mean((0,2))
    for model,z in preds.items():
        assert z.shape==y.shape and np.isfinite(z).all()
        val=z.reshape(-1,len(h),3).mean((0,2))
        for k,cell in enumerate(u):outputs.append([site,cell,h[k],model,obs[k],val[k]])
        for label,mask in [('all',abs(h[i]-h[j])>=0),('strict',abs(h[i]-h[j])<=10)]:
            truth=obs[i]-obs[j]
            est=val[i]-val[j]
            q=mask&(abs(truth)>1e-10)
            hit=np.where(abs(est)<1e-10,.5,(truth*est>0).astype(float))
            ids=np.arange(len(u)) if label=='all' else np.union1d(i[q],j[q])
            scores.append([site,label,model,len(ids),q.sum(),100*abs(val[ids]-obs[ids]).mean(),100*hit[q].mean(),100*abs(est[q]-truth[q]).mean(),((z-y)**2).mean()])
def save(a,names,name):
    t=pd.DataFrame(a,columns=names.split())
    t.to_csv(out/(name+'.csv'),index=False)
    return t
save(outputs,'site cell h model obs pred','predictions')
save(cover,'site frames days cells intervals satellite_fraction satellite_frames gaps10min','coverage')
save(events,'site model formation persistence dissipation','events')
pd.DataFrame(coef).to_csv(out/'coefficients.csv',index=False)
s=save(scores,'site scope model cells pairs mae_pp rank_pct gap_pp mse','scores')
assert s.notna().all().all()
summary=s.groupby(['scope','model'])[['mae_pp','rank_pct','gap_pp','mse']].mean()
summary.to_csv(out/'summary.csv')
print('RESULT',summary.loc['all'].to_dict('index'))
