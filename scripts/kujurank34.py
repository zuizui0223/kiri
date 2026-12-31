"""Assign humidity-model hourly profiles by wind-model rank within each Kuju elevation band."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.warp import reproject,Resampling

out=Path('soft33')
out.mkdir(exist_ok=True)
p=np.load('crop32/scan.npz')
T=pd.DatetimeIndex(p['t'])
assert len(T)==729 and T.is_unique
with rio.open('gr/Kuju.tif') as g, rio.open(next(Path('v11').rglob('*_fog_by_hour_may-oct.tif'))) as src:
    lab=g.read(1).astype(int).ravel()
    strength=g.read(2).astype(float).ravel()
    b=np.full((3,*g.shape),65535,np.uint16)
    assert np.allclose(src.scales,.0001)
    for j in range(3):
        reproject(rio.band(src,4+j),b[j],src_nodata=65535,dst_transform=g.transform,dst_crs=g.crs,dst_nodata=65535,resampling=Resampling.nearest)
B=b.reshape(3,-1).T*.0001
valid=(lab>=-1)&(B<=1).all(1)
h=p['h'].ravel()
levels=h//50*50
K=p['u']
take=valid[K]
u=K[take]
# Fixed original camera rule. Check it against old data, never tune on new cells.
a=pd.read_pickle('r14/ten.pkl')
a=a[a.cam.isin([58,59,60,101])&a.t.dt.month.between(5,10)]
r=a[a.hid==1][['d','seen']].drop_duplicates().sort_values('d')
ratio=np.interp(p['dist']/1000,r.d,r.seen)
def hidden(rho,amp):
    return -1.51-9.98*rho-1.99*np.log(np.clip(amp,.02,3))>0
old=a[(a.cam==101)&a.t.isin(T)]
assert (hidden(old.rho,old.amp)==(old.p_old>.5)).mean()>.999
mask=hidden(p['rho'],p['ratio'])
oldref=old.pivot(index='t',columns='pid',values='old').loc[T,p['old']].to_numpy()
assert np.isfinite(oldref).all()
print('DATA old agreement',np.mean(mask[:,len(K):]==oldref))
Y=(mask[:,:len(K)]*ratio)[:,take]
assert 21207 in u and 21208 in u
G=levels[u]
L=lab[u]
v=B[u]
sites=pd.DataFrame(dict(cell=u,cluster=L,z=h[u],ray_z=p['ray'][take],distance=p['dist'][take],old_overlap=p['overlap'][take],npx=p['npx'][take],strength=strength[u],rho90=np.percentile(p['rho'][:,:len(K)],90,axis=0)[take]))
sites.to_csv(out/'cells.csv',index=False)
years=sorted(T.year.unique())
freq={year:np.stack([Y[(T.year==year)&(T.hour==hr)].mean(0) for hr in (9,12,15)],1) for year in years}
assert all(np.isfinite(f).all() for f in freq.values())
clusters=np.unique(L[L>=0])
groups=[np.flatnonzero(G==g) for g in np.unique(G)]

from kuju_features33 import kernels
from scipy.spatial.distance import cdist
from scipy.linalg import solve
i,j=np.triu_indices(len(u),1)
same=G[i]==G[j]
i,j=i[same],j[same]
assert len(i)==511 and len(u)==109 and (L<0).sum()==106
gap=abs(h[u[i]]-h[u[j]])
distances=100*cdist(np.c_[u//201,u%201],np.c_[u//201,u%201])
dist=distances[i,j]
buffer=distances<500
masks,lookup=np.unique(np.vstack([buffer,buffer[i]|buffer[j]]),axis=0,return_inverse=True)
lookup=lookup.ravel()
single,paired=lookup[:len(u)],lookup[len(u):]
assert np.all(masks[single]==buffer) and np.all(masks[paired]==(buffer[i]|buffer[j]))
err=np.stack([(np.mean([freq[y] for y in years if y!=year],0)-v).mean(1) for year in years],1)
def train(gram):
    alpha=np.zeros((len(u),len(masks),4))
    coeff=np.zeros((len(clusters),len(masks),4))
    for f,omit in enumerate(masks):
        keep=~omit
        C=np.zeros((len(u),len(u)))
        for ix in groups:
            q=ix[keep[ix]]
            if len(q)>=2:C[np.ix_(q,q)]=np.eye(len(q))-1/len(q)
        residual=C@err
        for a0,k in enumerate(clusters):
            q=(np.diag(C)>0)&(L==k)
            w=strength[u[q]]
            coeff[a0,f]=.5*w@residual[q]/max(1,w.sum())
        if gram is not None:
            # Fit only within-band contrasts among retained sites.
            alpha[:,f]=.5*C@solve(C@gram@C+np.eye(len(u)),residual,assume_a='pos')
            assert np.all(alpha[omit,f]==0)
    return alpha.reshape(len(u),-1),coeff.reshape(len(clusters),-1)

bands=[np.flatnonzero(valid&(levels==g)) for g in np.unique(levels[valid])]
audits=[];pred=[];pairs=[];scores=[]

models={}
for name,K,rows in kernels(p,valid,u):
    if name in ('wind','soft'):
        models[name]=(K,*train(K[rows]))
n=len(masks)*len(years)
grid=np.flatnonzero(valid)
def band(ix,name):
    K,a,c=models[name]
    d=np.zeros((len(ix),n))
    for k0,k in enumerate(clusters):
        sel=lab[ix]==k
        d[sel]=strength[ix[sel],None]*c[k0]
    noise=lab[ix]<0
    if K is not None and noise.any():
        d[noise]=K[np.searchsorted(np.flatnonzero(valid),ix[noise])]@a
    d-=d.mean(0)
    scale=np.ones(n)
    for sign,margin in [(1,1-B[ix].max(1)),(-1,B[ix].min(1))]:
        ratio=np.divide(margin[:,None],abs(d),out=np.ones_like(d),where=d*sign>0)
        scale=np.minimum(scale,ratio.min(0))
    d*=scale
    assert np.all(d+B[ix].min(1)[:,None]>=-1e-10) and np.all(d+B[ix].max(1)[:,None]<=1+1e-10)

    return d

# Assign 3-hour vectors as units. Pool tied wind ranks to avoid spatial index tie breaks.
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
profiles={k:np.empty((len(u),n,3)) for k in methods}
area={k:np.zeros((n,3)) for k in methods}
for ix in bands:
    w=band(ix,'wind')
    s=band(ix,'soft')
    take=np.flatnonzero(G==levels[ix[0]])
    pos=np.searchsorted(ix,u[take])
    base=B[ix]
    for name in methods:
        drift=0.
        change=0.
        for l in range(0,n,96):
            f=slice(l,min(n,l+96))
            if name=='fusion':
                z=reorder(base,w[:,f].T,s[:,f].T)
            elif name=='v11':
                z=np.broadcast_to(base,(f.stop-l,len(ix),3))
            else:
                z=base+(w if name=='wind' else s)[:,f].T[:,:,None]
            assert z.min()>=-1e-10 and z.max()<=1+1e-10
            total=(z-base).sum(1)
            drift=max(drift,abs(total).max()/len(ix))
            area[name][f]+=total
            change+=abs(z-base).sum()
            profiles[name][take,f]=z[:,pos].transpose(1,0,2)
        assert drift<1e-10
        audits.append([name,levels[ix[0]],len(ix),n,drift,100*change/(len(ix)*n*3)])
for name in methods:
    assert abs(area[name]).max()/len(grid)<1e-10
    print('DATA',name,n,abs(area[name]).max()/len(grid))
    D=profiles[name].reshape(len(u),len(masks),4,3)
    for t,year in enumerate(years):
        target=freq[year]
        z=D[np.arange(len(u)),single,t]
        obs=target.mean(1)
        diff=obs[i]-obs[j]
        left=D[i,paired,t].mean(1)
        right=D[j,paired,t].mean(1)
        est=left-right
        method=name
        hit=np.where(abs(diff)<1e-10,np.nan,np.where(abs(est)<1e-10,.5,(diff*est>0).astype(float)))
        for m,k in enumerate(u):pred.append([year,method,k,G[m],L[m],obs[m],z[m].mean(),abs(target[m]-z[m]).mean()])
        for pair_id,(a1,b1) in enumerate(zip(i,j)):pairs.append([year,method,u[a1],u[b1],G[a1],gap[pair_id],dist[pair_id],diff[pair_id],est[pair_id],hit[pair_id],left[pair_id],right[pair_id],obs[a1],obs[b1]])
        for scope,cells,pair in [('all',G>=600,gap>=0),('strict',G>=600,gap<=10),('strict500',G>=600,(gap<=10)&(dist>=500)),('extension',G==1050,G[i]==1050),('noise',L<0,(L[i]<0)&(L[j]<0)),('near',np.isin(u,[21207,21208]),(u[i]==21207)&(u[j]==21208))]:
            scores.append([year,method,scope,cells.sum(),100*abs(obs[cells]-z.mean(1)[cells]).mean(),100*abs(target[cells]-z[cells]).mean(),np.isfinite(hit[pair]).sum(),np.nanmean(hit[pair]),100*abs(est[pair]-diff[pair]).mean()])


def save(rows,cols,name):
    df=pd.DataFrame(rows,columns=cols.split())
    df.to_csv(out/(name+'.csv'),index=False)
    return df
save(audits,'method band cells surfaces band_drift mean_abs_change_pp','audit')
save(pred,'year method cell band cluster obs pred hourly_mae','predictions')
save(pairs,'year method a b band dz distance obs pred hit left right obs_left obs_right','pairs')
s=save(scores,'year method scope cells mae_pp hourly_mae_pp pairs rank gap_pp','scores')
m=s.groupby(['scope','method'])[['mae_pp','hourly_mae_pp','rank','gap_pp']].mean()
m.to_csv(out/'summary.csv')

prev=pd.read_csv('docs/kuju33/summary.csv').set_index(['scope','method'])
ref=prev[prev.index.get_level_values('method').isin(['v11','wind','soft'])]
assert np.allclose(ref.values,m.loc[ref.index].values,atol=1e-10,rtol=0)
print('RESULT',m.loc['all'].to_dict('index'))
