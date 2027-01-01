from kyu49metrics import Path,pd,np,rio,score
from scipy.ndimage import gaussian_filter
import hashlib
out=Path('transfer54');out.mkdir(exist_ok=True)
def read(p):return pd.read_csv(p+'/cells.csv')[['site','year','cell','elevation','obs']]
a=read('eval47')
b=pd.concat([read('re48/pool'),read('re48/b'),read('overlap48')])
c=read('held49/primary')
d=read('held49/limited')
data=pd.concat([a,b,c,d],ignore_index=True)
assert not data.duplicated(['site','year','cell']).any()
assert np.isfinite(data.obs).all()

from scipy.special import expit
from scipy.optimize import minimize
assert set(a.year).isdisjoint(set(pd.concat([b,c,d]).year))
assert set(pd.to_datetime(pd.read_csv('feat51/times.csv').iloc[:,0]).dt.year).isdisjoint(set(data.year))
time=pd.DatetimeIndex(pd.to_datetime(pd.read_csv('feat51/times.csv').iloc[:,0]))
assert time.normalize().value_counts().eq(3).all()
assert len(time.to_period('M').unique())==24
print('DATA weather',len(time))
def center(x,z):
    x=x.copy()
    for lev in np.unique(z):
        m=z==lev
        x[m]-=x[m].mean(axis=0)
    return x
def by_rank(base,key,z):
    v=base.copy()
    for lev in np.unique(z):
        i=np.flatnonzero(z==lev)
        ids=i[np.lexsort((base[i],key[i]))]
        v[ids]=np.sort(base[i])
        assert np.array_equal(np.sort(v[i]),np.sort(base[i]))
    return v

def block(ids):return (ids//201//5)*100+ids%201//5
def metrics(g,v,local):
    ans=score(g,v)
    if not local:return ans
    ids=g.cell.to_numpy(int)
    i,j=np.triu_indices(len(ids),1)
    h=g.elevation.values;y=g.obs.values
    keep=(block(ids[i])==block(ids[j]))&(h[i]//50==h[j]//50)&(abs(y[i]-y[j])>1e-10)
    strict=keep&(abs(h[i]-h[j])<=10)
    delta=v[i]-v[j]
    hits=np.where(abs(delta)<1e-8,.5,(delta*(y[i]-y[j])>0).astype(float))
    ans[1:3]=[keep.sum(),strict.sum()]
    ans[7:]=[100*hits[q].mean() if q.any() else np.nan for q in [keep,strict]]
    return ans
def observed(train,base):
    # Learning needs only the common time series of each pair, never the evaluation year.
    q=train.pivot(index='cell',columns='year',values='obs')
    h=train.groupby('cell').elevation.first().reindex(q.index).values
    ids=q.index.to_numpy(int)
    i,j=np.triu_indices(len(q),1)
    same=h[i]//50==h[j]//50
    i,j=i[same],j[same]
    diff=q.values[i]-q.values[j]
    n=np.isfinite(diff).sum(1)
    good=(n>=2)&(((diff>1e-10).sum(1)==n)|((diff< -1e-10).sum(1)==n))
    lo=np.min(np.where(np.isfinite(diff),abs(diff),np.inf),axis=1)
    left=ids[i[good]];right=ids[j[good]]
    sign=np.sign(np.nansum(diff[good],axis=1))
    vals=base.copy()
    used=set()
    for p in np.argsort(-lo[good],kind='stable'):
        l,r=left[p],right[p]
        if l in used or r in used or (base[l]-base[r])*sign[p]>=0:continue
        vals[l],vals[r]=base[r],base[l]
        used.update([l,r])
    return vals,left,right,sign,int((n>=2).sum()),len(used)//2
def terrain(train,base,X,valid,band):
    coeff=[]
    for _,t in train.groupby('year'):
        k=t.cell.to_numpy(int)
        z=t.elevation.to_numpy()//50
        x=center(X[k],z);y=center(t.obs.to_numpy(),z)
        coeff.append(np.linalg.solve(x.T@x+len(k)*.25*np.eye(x.shape[1]),x.T@y))
    co=np.array(coeff)
    # Minimum recurring signal, no coefficients with conflicting signs.
    w=np.where((co>0).all(0),co.min(0),np.where((co<0).all(0),co.max(0),0))
    v=base.copy()
    if np.any(w):
        key=X@w
        for k in np.unique(band[valid]):
            ids=np.flatnonzero(valid&(band==k))
            ix=ids[np.lexsort((base[ids],key[ids]))]
            v[ix]=np.sort(base[ids])
    return v,w
features='z east north slope relief500 relief1500 up down rh wet wet_up dry_down'.split()
rows=[];log=[];coef=[];learn=[];tiles={};pred=[]
with rio.open(next(Path('candidate').glob('*.tif'))) as ds,rio.open('stable50/fixed50.tif') as prior:
    profile=ds.profile.copy();profile.update(count=3,compress='deflate')
    for w in pd.read_csv('candidate/windows.csv').itertuples():
        site=w.site
        win=rio.windows.Window(w.col,w.row,201,201)
        v13,base,reg,height=ds.read(window=win).reshape(4,-1).astype(float)
        ok=reg==w.id
        fb,prev=prior.read(window=win).reshape(2,-1).astype(float)
        assert np.array_equal(fb,base)
        band=height[ok]//50
        F=np.load('feat51/'+site+'.npz')
        assert np.array_equal(F['cell'],np.flatnonzero(ok)) and np.allclose(F['X'][:,0],height[ok])
        X=center(F['X'],band)
        X/=np.maximum(X.std(0),1e-8)
        idx=np.full(len(ok),-1,int);idx[ok]=np.arange(ok.sum())
        train=a[a.site==site]
        q=train.pivot(index='cell',columns='year',values='obs')
        assert q.shape[1]==2 and q.notna().all().all()
        h=train.groupby('cell').elevation.first().reindex(q.index).values
        k=idx[q.index.to_numpy(int)]
        assert (k>=0).all()
        i,j=np.triu_indices(len(k),1)
        delta=q.values[i]-q.values[j]
        same=h[i]//50==h[j]//50
        stable=same&((delta>1e-10).all(1)|(delta< -1e-10).all(1))
        D=(X[k[i[stable]]]-X[k[j[stable]]])*np.sign(delta[stable,:1])
        assert len(D)>0
        learn.append([site,*q.columns,len(q),same.sum(),len(D)])

        ends=np.stack([q.index.values[i[stable]],q.index.values[j[stable]]],axis=1)
        tiles[site]=(win,ok,idx,band,base[ok],v13[ok],prev[ok],X,D,ends)

        grid=height.reshape(201,201);valid=ok.reshape(201,201)
        def smooth(s):
            return gaussian_filter(np.where(valid,grid,0.),s)/np.maximum(gaussian_filter(valid.astype(float),s),1e-8)
        dy,dx=np.gradient(smooth(1))
        Z=np.stack([base,height,dx.ravel(),dy.ravel(),(grid-smooth(5)).ravel(),(grid-smooth(15)).ravel()],1)
        Z[ok]=center(Z[ok],band)
        Z[ok]/=np.maximum(Z[ok].std(0),1e-8)
        Z[~ok]=0
        tv,wt=terrain(train,base,Z,ok,height//50)
        assert np.allclose(tv[ok],prev[ok])
        pv=observed(train,base)[0]
        tiles[site]+= (Z[ok],wt,pv[ok],height[ok])
from functools import lru_cache
sites=list(tiles)
test=pd.concat([b.assign(panel='four'),c.assign(panel='two'),d.assign(panel='limited')],ignore_index=True)
def allowed(ids,exclude):
    if not len(exclude):return np.ones(len(ids),bool)
    return (~np.isin(block(ids),block(exclude)))&((((ids[:,None]//201-exclude//201)**2+(ids[:,None]%201-exclude%201)**2)>25).all(axis=1))
@lru_cache(None)
def fit(use,cut='',ex=()):
    dims=[1,2,3,6,7,8,9,10,11]
    sets=[]
    for s in use:
        D,ends=tiles[s][8:10]
        mask=allowed(ends.ravel(),np.array(ex,int)).reshape(-1,2).all(1) if s==cut else np.ones(len(D),bool)
        if mask.any():sets.append((s,D[mask],len(D)))
    def fun(w):
        loss=.125*w[:12]@w[:12];grad=np.zeros_like(w);grad[:12]=.25*w[:12]
        for n,(s,x,num) in enumerate(sets):
            sl=slice(12+9*n,21+9*n)
            vec=w[:12].copy();vec[dims]+=w[sl]
            z=x@vec
            loss+=(.25*(w[sl]@w[sl])+np.logaddexp(0,-z).sum()/num)/len(sets)
            g=-x.T@expit(-z)/(num*len(sets))
            grad[:12]+=g
            grad[sl]=.5*w[sl]/len(sets)+g[dims]
        return loss,grad
    res=minimize(fun,np.zeros(12+9*len(sets)),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-12})
    assert res.success
    v={s:res.x[:12].copy() for s in sites}
    for n,(s,_,_) in enumerate(sets):v[s][dims]+=res.x[12+9*n:21+9*n]
    return v
@lru_cache(40)
def expert(s,use,cut='',ex=()):
    _,ok,idx,band,base,_,prev,X,D,ends,Z,wt,pv,_=tiles[s]
    ht=by_rank(base,X@fit(use,cut,ex)[s],band)
    tr=prev
    if s not in use or s==cut:
        co=np.mean([tiles[k][11] for k in use if k!=s],axis=0)
        if s==cut:
            t=a[a.site==s]
            t=t[allowed(t.cell.to_numpy(),np.array(ex,int))].copy()
            if t.cell.nunique()>=2 and t.year.nunique()==2:
                t['cell']=idx[t.cell.to_numpy()]
                _,local=terrain(t,base,Z,np.ones(len(base),bool),band)
                if np.any(local):co=local
        tr=by_rank(base,Z@co,band)
    return np.stack([tr,pv if s in use and s!=cut else base,ht],1)

from scipy.spatial.distance import cdist
def restore(base,band,r,active):
    ans=base.copy()
    for z in np.unique(band[active]):
        k=np.where(active&(band==z))[0]
        x=base[k]+r[k]
        if not np.any(r[k]):continue
        t=base[k].sum()
        offset=(t-x.sum())/len(k)
        if (x+offset).min()<0 or (x+offset).max()>1:
            lo,hi=-3.,3.
            for _ in range(50):
                offset=(lo+hi)/2
                if np.clip(x+offset,0,1).sum()<t:lo=offset
                else:hi=offset
        ans[k]=np.clip(x+offset,0,1)
        assert abs(ans[k].sum()-t)<1e-8
    assert (ans[~active]==base[~active]).all()
    return ans
def transfer(s,ex):
    win,ok,idx,band,base,v13,prev,X,D,ends,Z,wt,pv,h=tiles[s]
    t=a[a.site==s]
    t=t[allowed(t.cell.to_numpy(),np.array(ex,int))]
    q=t.pivot(index='cell',columns='year',values='obs')
    edges=ends[allowed(ends.ravel(),np.array(ex,int)).reshape(-1,2).all(1)]
    if not len(edges):
        return base,base,np.zeros(len(base)),0,0,np.nan
    left,right=edges.T
    dif=q.loc[left].values-q.loc[right].values
    assert (dif.prod(axis=1)>0).all()
    smaller=dif[np.arange(len(left)),np.argmin(np.abs(dif),axis=1)]
    resid=(smaller-(base[idx[left]]-base[idx[right]]))/2
    anchors,inv=np.unique(np.r_[left,right],return_inverse=True)
    v=np.bincount(inv,weights=np.r_[resid,-resid])/np.bincount(inv)
    src=idx[anchors]
    ids=np.where(ok)[0]
    xy=np.c_[ids//201,ids%201]*100.
    dist=cdist(xy,xy[src],'sqeuclidean')
    dh=np.square(h[:,None]-h[src])
    support=(dist<=3000**2)&(dh<=600**2)
    active=support.any(1)
    W=np.exp(-.5*(dist/1000**2+dh/200**2))*support
    near=restore(base,band,(W@v)/(1+W.sum(1)),active)
    for start,stop in [(0,6),(6,8),(8,12)]:
        F=X[:,start:stop]
        W*=np.exp(-.5*cdist(F,F[src],'sqeuclidean')/(stop-start))
    mass=W.sum(1)
    val=restore(base,band,(W@v)/(1+mass),active)
    mind=np.sqrt(dist[idx[np.array(ex,int)]].min()) if ex else np.nan
    if ex:assert mind>500 and not np.isin(block(anchors),block(np.array(ex))).any()
    return val,near,mass,len(anchors),len(edges),mind
audit=[];maps={}
for s in sites:
    win,ok,idx,band,base,v13,prev=tiles[s][:7]
    g=test[test.site==s]
    ids=np.unique(g.cell.to_numpy())
    for local in [False,True]:
        mode='block_year' if local else 'year'
        results={}
        for part in (np.unique(block(ids)) if local else [-1]):
            target=ids[block(ids)==part] if local else ids
            ex=tuple(target) if local else ()
            tr,pair,hr=expert(s,tuple(sites),s if local else '',ex).T
            val,near,mass,n,p,mind=transfer(s,ex)
            fields=dict(v12=base,v13=v13,stable50=prev,terrain_refit=tr,hier52=hr,
                        equal=(tr+hr)/2 if local else (tr+pair+hr)/3,
                        no_transfer=(tr+base+hr)/3,distance=(tr+near+hr)/3,
                        analog=(tr+val+hr)/3,transferred_pair=val)
            if not local:maps[s]=np.stack([base,val,fields['analog']])
            k=idx[target]
            assert (k>=0).all()
            for name,x in fields.items():
                if name!='v13':assert abs(x.mean()-base.mean())<1e-11
                if name not in results:results[name]=np.full(len(base),np.nan)
                results[name][k]=x[k]
            audit.append([mode,s,part,len(k),n,p,mind,int((mass[k]>0).sum()),mass[k].mean(),base.mean(),fields['analog'].mean()])
        for (panel,year),y in g.groupby(['panel','year']):
            k=idx[y.cell.to_numpy()]
            for name,v in results.items():
                assert np.isfinite(v[k]).all()
                rows.append([panel,mode,s,year,name,*metrics(y,v[k],local)])
            pred.extend([[panel,mode,s,year,cell,obs,*[v[j] for v in results.values()]] for cell,obs,j in zip(y.cell,y.obs,k)])
    print('DATA done',s)
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    profile=src.profile.copy();profile.update(count=3,compress='deflate',dtype='float64')
    with rio.open(out/'transfer54.tif','w',**profile) as ds:
        ds.descriptions=('v12','pair_transfer','equal_transfer_year')
        ds.update_tags(status='experimental; full training footprint, not spatial cross-validation',author='zuizui0223')
        for s in sites:
            win,ok=tiles[s][:2]
            buf=np.full((3,len(ok)),-9999.)
            buf[:,ok]=maps[s]
            ds.write(buf.reshape(3,201,201),window=win)
with rio.open(out/'transfer54.tif') as ds:
    for s in sites:
        win,ok=tiles[s][:2]
        assert np.array_equal(ds.read(window=win).reshape(3,-1)[:,ok],maps[s])
    assert sum((ds.read(3,window=w)>=0).sum() for _,w in ds.block_windows(3))==107618
def save(t,cols,n):
    df=pd.DataFrame(t,columns=cols.split());df.to_csv(out/(n+'.csv'),index=False);return df
save(audit,'mode site block n_eval anchors pairs nearest_m supported mean_mass base_mean mix_mean','audit')
save(pred,'panel mode site year cell obs '+' '.join(results),'predictions')
r=save(rows,'panel mode site year model n pairs strict_pairs obs pred mae bias concord strict','years')
cols=['mae','bias','concord','strict']
m=r.groupby(['panel','mode','site','model'])[cols].mean()
m.to_csv(out/'mountains.csv')
u=m.groupby(['panel','mode','model']).mean()
u.to_csv(out/'summary.csv')
keys=['panel','mode','site','year','model']
q=pd.read_csv('prior53/years.csv')
q=q[q.model.isin(['v12','v13','stable50','hier52','terrain_refit','equal'])&(q['mode']!='mountain_year')]
assert np.allclose(r.set_index(keys).loc[q.set_index(keys).index,cols],q[cols],equal_nan=True)
joint=[]
for key,g in r.groupby(keys[:-1]):
    v=g.set_index('model')
    def win(ref):return v.loc['analog','mae']<v.loc[ref,'mae'] and v.loc['analog','concord']>v.loc[ref,'concord']
    joint.append([*key,win('v13'),win('stable50'),win('v13') and win('stable50'),win('no_transfer'),win('distance'),win('equal')])
save(joint,'panel mode site year vs13 vs50 both vs_no_transfer vs_distance vs_equal','joint')
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'transfer54.tif').read_bytes()).hexdigest()+'  transfer54.tif\n')
