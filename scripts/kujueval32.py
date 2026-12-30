"""Frozen Kuju grid, V1.1 by hour. Year and year+site held out."""
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.warp import reproject,Resampling

out=Path('eval32')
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
# Center a unit correction over the whole valid DEM band including noise.
design=np.zeros((len(lab),len(clusters)))
for j,k in enumerate(clusters):design[lab==k,j]=strength[lab==k]
bands=[np.flatnonzero(valid&(levels==g)) for g in np.unique(levels[valid])]
for ix in bands:design[ix]-=design[ix].mean(0)
assert np.max(abs(design[valid].mean(0)))<1e-10
assert max(abs(design[ix].mean(0)).max() for ix in bands)<1e-10
pred=[]; pairs=[]; audits=[]; scores=[]
i,j=np.triu_indices(len(u),1)
same=G[i]==G[j]
i,j=i[same],j[same]
gap=abs(h[u[i]]-h[u[j]])
dist=100*np.hypot(u[i]//201-u[j]//201,u[i]%201-u[j]%201)
for year in years:
    target=freq[year]
    err=np.mean([freq[y] for y in years if y!=year],0)-v
    cache={}
    def fit(exclude):
        if exclude in cache:return cache[exclude]
        keep=~np.isin(u,exclude)
        coef=np.zeros(len(clusters))
        for a0,k in enumerate(clusters):
            vals=[]; weights=[]
            for ix in groups:
                q=ix[keep[ix]]
                if len(q)<2:continue
                for m in q[L[q]==k]:
                    vals.append((err[m]-err[q].mean(0)).mean())
                    weights.append(strength[u[m]])
            coef[a0]=.5*np.dot(weights,vals)/max(1,sum(weights))
        delta=design@coef
        for ix in bands:
            d=delta[ix]
            if not np.any(d): continue
            # One common shrinkage in the band, across all three hours.
            margin=np.where(d>0,1-B[ix].max(1),B[ix].min(1))
            scale=np.min(margin[d!=0]/abs(d[d!=0]),initial=1.)
            delta[ix]*=scale
        q=B+delta[:,None]
        assert q[valid].min()>=-1e-10 and q[valid].max()<=1+1e-10
        drift=max(abs((q[ix]-B[ix]).mean(0)).max() for ix in bands)
        area=abs((q[valid]-B[valid]).mean(0)).max()
        assert max(drift,area)<1e-10
        audits.append([year,str(exclude),valid.sum(),len(bands),drift,area,*coef])
        cache[exclude]=q[u]
        return q[u]
    for method in ['v11','year','year_site','buffer500']:
        def omit(*ids):
            if method!='buffer500':return tuple(map(int,ids))
            keep=np.ones(len(u),bool)
            for k in ids:keep &= np.hypot(u//201-k//201,u%201-k%201)>=5
            return tuple(map(int,u[~keep]))
        z=v.copy()
        if method=='year':z=fit(())
        if method in ('year_site','buffer500'):
            for m in range(len(u)):z[m]=fit(omit(u[m]))[m]
        obs=target.mean(1)
        diff=obs[i]-obs[j]
        est=z.mean(1)[i]-z.mean(1)[j]
        if method in ('year_site','buffer500'):
            for n,(a1,b1) in enumerate(zip(i,j)):
                if L[a1]==L[b1]==-1:
                    est[n]=v[a1].mean()-v[b1].mean()
                else:
                    t=fit(omit(u[a1],u[b1]))
                    est[n]=(t[a1]-t[b1]).mean()
        hit=np.where(abs(diff)<1e-10,np.nan,np.where(abs(est)<1e-10,.5,(diff*est>0).astype(float)))
        for m,k in enumerate(u):pred.append([year,method,k,G[m],L[m],obs[m],z[m].mean(),abs(target[m]-z[m]).mean()])
        for n,(a1,b1) in enumerate(zip(i,j)):pairs.append([year,method,u[a1],u[b1],G[a1],gap[n],dist[n],diff[n],est[n],hit[n]])
        for scope,cells,pair in [('all',G>=600,gap>=0),('strict',G>=600,gap<=10),('strict500',G>=600,(gap<=10)&(dist>=500)),('extension',G==1050,G[i]==1050),('near',np.isin(u,[21207,21208]),(u[i]==21207)&(u[j]==21208))]:
            scores.append([year,method,scope,cells.sum(),100*abs(obs[cells]-z.mean(1)[cells]).mean(),100*abs(target[cells]-z[cells]).mean(),np.isfinite(hit[pair]).sum(),np.nanmean(hit[pair]),100*abs(est[pair]-diff[pair]).mean()])
def save(rows,cols,name):
    df=pd.DataFrame(rows,columns=cols.split())
    df.to_csv(out/(name+'.csv'),index=False)
    return df
save(audits,'year exclude n bands band_drift area_drift '+' '.join('coef'+str(k) for k in clusters),'audit')
save(pred,'year method cell band cluster obs pred hourly_mae','predictions')
save(pairs,'year method a b band dz distance obs pred hit','pairs')
s=save(scores,'year method scope cells mae_pp hourly_mae_pp pairs rank gap_pp','scores')
m=s.groupby(['scope','method'])[['mae_pp','hourly_mae_pp','rank','gap_pp']].mean()
m.to_csv(out/'summary.csv')
print('RESULT',len(u),len(i),len(audits),m.to_string())
