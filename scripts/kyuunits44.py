"""Keep V1.2 frequencies within each 50-m band and terrain unit."""
from pathlib import Path
import heapq
import numpy as np,pandas as pd,rasterio as rio
from scipy.ndimage import gaussian_filter
out=Path('units44')
out.mkdir(exist_ok=True)
d=pd.read_csv('test37/predictions.csv').query("model=='v12'").copy()
d.period=d.period.astype(str)
C=pd.read_csv('local43/choices.csv').set_index('site')
terrain=np.load('input37/terrain.npz')['z']
def units(Z):
    # Priority flood from the edge of a buffered tile. Direct flats to their spill path.
    a=gaussian_filter(np.nan_to_num(Z),1.5)/np.maximum(gaussian_filter(np.isfinite(Z).astype(float),1.5),1e-8)
    dy,dx=np.gradient(a)
    aspect=np.floor((np.arctan2(-dx,dy)+np.pi/4)/(np.pi/2)).astype(int)%4
    n,m=a.shape
    edge=np.ones_like(a,bool)
    edge[1:-1,1:-1]=False
    seen=edge.copy()
    Q=[(a[i,j],i,j) for i,j in zip(*np.where(edge))]
    heapq.heapify(Q)
    parent=np.arange(n*m).reshape(a.shape)
    nb=[(i,j,np.hypot(i,j)) for i in [-1,0,1] for j in [-1,0,1] if i or j]
    raw=a.copy()
    while Q:
        z,i,j=heapq.heappop(Q)
        for di,dj,_ in nb:
            u,v=i+di,j+dj
            if 0<=u<n and 0<=v<m and not seen[u,v]:
                seen[u,v]=True
                a[u,v]=max(a[u,v],z)
                parent[u,v]=i*m+j
                heapq.heappush(Q,(a[u,v],u,v))
    ids=np.arange(n*m).reshape(a.shape)
    best=np.zeros_like(a)
    for di,dj,dist in nb:
        slope=(a-np.roll(a,(di,dj),(0,1)))/dist
        take=(slope>best)&~edge
        parent[take]=np.roll(ids,(di,dj),(0,1))[take]
        best[take]=slope[take]
    parent[raw<600]=ids[raw<600]
    p=parent.ravel()
    for _ in range(17):p=p[p]
    assert np.array_equal(p,parent.ravel()[p])
    # Group nearby exits into 1 km outlet cells.
    drain=(p//m//10)*100+(p%m//10)
    return [u[20:-20,20:-20] for u in (aspect,drain.reshape(a.shape))]
def permute(base,score,group):
    order=np.argsort(group)
    result=base.copy()
    for k in np.split(order,np.flatnonzero(np.diff(group[order]))+1):
        if len(k)<2:continue
        _,inv,n=np.unique(score[k],return_inverse=True,return_counts=True)
        result[k]=(np.add.reduceat(np.sort(base[k]),np.r_[0,np.cumsum(n)[:-1]])/n)[inv]
    return result
scores=[];audit=[]
for site,q in d.groupby('site'):
    with rio.open('local43/'+site+'.tif') as ds,rio.open('map42/'+site+'.tif') as ref,rio.open('test37/kyushu37.tif') as src:
        T=ds.transform
        assert ref.transform==T
        col,row=(~src.transform)*(T.c,T.f)
        l,t=round(col),round(row)
        z=ref.read(5)
        ok=z>=600
        base=ds.read(1)[ok].astype(float)
        chosen=C.loc[site,'model']
        prev=ds.read(ds.descriptions.index(chosen)+1)[ok].astype(float)
        if chosen!='v12':score=ref.read(ref.descriptions.index(chosen.rstrip('015'))+1)[ok]
        profile=ds.profile.copy()
    asp,dr=units(terrain[t-20:t+221,l-20:l+221])
    assert np.allclose(z[ok],terrain[t:t+201,l:l+201][ok])
    band=(z[ok]//50).astype(int)
    maps={'v12':base,'mountain':prev}
    for name,key in [('aspect',asp),('drainage',dr),('nested',dr*4+asp)]:
        group=key[ok]*100+band
        if chosen=='v12':v=base.copy()
        else:
            v=permute(base,score,group)
            if chosen.endswith('50'):v=(v+base)/2
        maps[name]=v
        a=pd.DataFrame({'group':group,'base':base,'v':v.astype('f').astype(float)})
        G=a.groupby('group')
        drift=(G.base.mean()-G.v.mean()).abs().max()
        assert drift<1e-7
        audit.append([site,name,len(base),len(np.unique(key[ok])),G.ngroups,int((G.size()==1).sum()),int((abs(v-base)>1e-8).sum()),drift])
    profile.update(count=len(maps))
    with rio.open(out/(site+'.tif'),'w',**profile) as ds:
        for n,(key,v) in enumerate(maps.items(),1):
            buf=np.full(z.shape,-9999,'f');buf[ok]=v
            ds.write(buf,n);ds.set_band_description(n,key)
    with rio.open(out/(site+'.tif')) as ds:
        A=ds.read().astype(float)
        for b in np.unique(band):
            assert np.ptp(A[:,ok][:,band==b].mean(1))<1e-7
    for year,g in q.groupby('period'):
        k=g.cell.to_numpy(int)
        V=A[:,k//201,k%201]
        assert np.allclose(V[0],g.pred,atol=1e-8)
        h=g.height.to_numpy()
        b=g.dsm.to_numpy()//50
        y=g.obs.to_numpy()
        i,j=np.triu_indices(len(y),1)
        target=y[i]-y[j]
        same=(h[i]//50==h[j]//50)&(abs(target)>1e-10)
        strict=same&(abs(h[i]-h[j])<=10)
        dem=(b[i]==b[j])&(abs(target)>1e-10)
        for key,v in zip(maps,V):
            delta=v[i]-v[j]
            hit=np.where(abs(delta)<1e-8,.5,delta*target>0)
            scores.append([site,year,key,len(y),same.sum(),100*abs(v-y).mean(),100*(v-y).mean(),100*hit[same].mean(),100*hit[strict].mean(),100*hit[dem].mean()])
r=pd.DataFrame(scores,columns='site year model n pairs mae bias rank_pct strict_pct dem_pct'.split())
pd.DataFrame(audit,columns='site unit pixels units strata singleton changed drift'.split()).to_csv(out/'audit.csv',index=False)
r.to_csv(out/'scores.csv',index=False)
metrics=['mae','bias','rank_pct','strict_pct','dem_pct']
tests=[]
for site,g in r.groupby('site'):
    years=sorted(g.loc[g.year.str.isnumeric(),'year'].unique())
    assert int(years[0])==C.loc[site,'training_year']
    for tag,subset in [('forward',g[g.year.isin(years[1:])]),('complete2026',g[g.year=='stage36']),('partial2026',g[g.year=='new_days'])]:
        if subset.empty:continue
        for name,row in subset.groupby('model')[metrics].mean().iterrows():tests.append([tag,site,name,*row])
a=pd.DataFrame(tests,columns=['test','site','model']+metrics)
prev=pd.read_csv('local43/mountains.csv').query("model=='first_year_choice'").set_index(['site','test'])
b=a.query("model=='mountain'").set_index(['site','test'])
assert np.allclose(b[metrics],prev.loc[b.index,metrics])
a.to_csv(out/'mountains.csv',index=False)
m=a.groupby(['test','model'])[metrics].mean()
m.to_csv(out/'summary.csv')
print(m.to_string())
