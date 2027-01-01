from kyu49metrics import Path,pd,np,rio,score
from scipy.ndimage import gaussian_filter
import hashlib
out=Path('moe53');out.mkdir(exist_ok=True)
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
        tiles[site]+= (Z[ok],wt,pv[ok])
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
    _,ok,idx,band,base,_,prev,X,D,ends,Z,wt,pv=tiles[s]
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
def losses(g,E,W,local):
    v=E@W.T
    y=g.obs.to_numpy();h=g.elevation.to_numpy()
    i,j=np.triu_indices(len(y),1)
    keep=(h[i]//50==h[j]//50)&(abs(y[i]-y[j])>1e-10)
    if local:
        u=block(g.cell.to_numpy());keep&=u[i]==u[j]
    err=abs(v-y[:,None]).mean(0)/.05
    if not keep.any():return err
    i,j=i[keep],j[keep]
    dif=v[i]-v[j]
    concord=np.where(abs(dif)<1e-8,.5,dif*(y[i]-y[j])[:,None]>0).mean(0)
    return err+(1-concord)/.1
def gate(site,year,mode,ex):
    spatial=mode!='year'
    W=np.array([[i,j,10-i-j] for i in range(11) for j in range(11-i) if not spatial or j==0],float)/10
    default=np.array([.5,0,.5]) if spatial else np.ones(3)/3
    dist=((W[:,None]-W[None,:])**2).sum(2)
    total=((W-default)**2).sum(1)
    local_idx={};n=0;local_n=0
    for s in sites:
        if mode=='mountain_year' and s==site:continue
        use=tuple(k for k in sites if mode!='mountain_year' or k not in [s,site])
        E=expert(s,use,site if ex else '',ex)
        train=test[(test.year!=year)&(test.site==s)]
        if ex and s==site:train=train[allowed(train.cell.to_numpy(),np.array(ex,int))]
        assert year not in set(train.year)
        loss=[losses(g,E[tiles[s][2][g.cell.to_numpy()]],W,mode=='block_year') for _,g in train.groupby('year') if len(g)>=2]
        if not loss:continue
        n+=len(loss)
        if s==site:local_n=len(loss)
        cost=sum(loss)[None,:]+2*dist
        total+=cost.min(1)
        local_idx[s]=cost.argmin(1)
    g=total.argmin()
    return W[local_idx[site][g]] if site in local_idx else W[g],W[g],default,n,local_n

audit=[];weights=[];maps={}
for s in sites:
    win,ok,idx,band,base,v13,prev=tiles[s][:7]
    partdata=test[test.site==s]
    allids=np.unique(partdata.cell)
    for mode in ['year','mountain_year','block_year']:
        local=mode=='block_year'
        use=tuple(k for k in sites if mode!='mountain_year' or k!=s)
        for yr,g in partdata.groupby('year'):
            panel=g.panel.iloc[0];ids=g.cell.to_numpy();k=idx[ids]
            models=dict(v12=base[k],v13=v13[k],stable50=prev[k])
            names=['terrain_refit','hier52','equal','global_gate','moe']
            if mode=='year':names.append('pair50')
            for name in names:models[name]=np.full(len(k),np.nan)
            for part in (np.unique(block(ids)) if local else [-1]):
                ex=tuple(allids[block(allids)==part]) if local else ()
                E=expert(s,use,s if local else '',ex)
                w,common,default,n,nloc=gate(s,yr,mode,ex)
                assert abs(w.sum()-1)<1e-10 and (mode=='year' or w[1]==0)
                if mode=='mountain_year':assert nloc==0 and s not in use
                weights.append([panel,mode,s,yr,part,n,nloc,*w,*common])
                val=E@w
                assert abs(val.mean()-base.mean())<1e-12
                audit.append([mode,s,yr,part,base.mean(),val.mean(),len(ex)])
                target=block(ids)==part if local else np.ones(len(k),bool)
                for name,x in zip(names,[E[:,0],E[:,2],E@default,E@common,val,E[:,1]]):
                    models[name][target]=x[k[target]]
            for name,v in models.items():
                assert np.isfinite(v).all()
                rows.append([panel,mode,s,yr,name,*metrics(g,v,local)])
            pred.extend([[panel,mode,s,yr,cell,y,v] for cell,y,v in zip(ids,g.obs,models['moe'])])
    # Post-validation demonstration map, excluded from every score.
    w,_,_,n,nloc=gate(s,-1,'year',())
    weights.append(['refit','all',s,-1,-1,n,nloc,*w,*([np.nan]*3)])
    maps[s]=expert(s,tuple(sites))@w
    print('DATA done',s,flush=True)
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    profile=src.profile.copy();profile.update(count=2,compress='deflate',dtype='float64')
    with rio.open(out/'moe53.tif','w',**profile) as ds:
        ds.descriptions=('v12','moe_all_calibration_years_not_scored')
        ds.update_tags(status='experimental refit only',author='zuizui0223')
        for s in sites:
            win,ok,idx,band,base=tiles[s][:5]
            buf=np.full((2,len(ok)),-9999.)
            buf[:,ok]=np.vstack([base,maps[s]])
            ds.write(buf.reshape(2,201,201),window=win)
with rio.open(out/'moe53.tif') as ds:
    for s in sites:
        win,ok,idx,band,base=tiles[s][:5]
        v=ds.read(2,window=win).ravel()[ok]
        assert abs(v.mean()-base.mean())<1e-12 and np.all((v>=0)&(v<=1))
    assert sum((ds.read(2,window=w)>=0).sum() for _,w in ds.block_windows(2))==107618
def save(t,cols,n):
    df=pd.DataFrame(t,columns=cols.split());df.to_csv(out/(n+'.csv'),index=False);return df
save(weights,'panel mode site year block gate_year_sites local_years terrain pairs hierarchy global_T global_P global_H','weights')
save(audit,'mode site year block base_mean moe_mean excluded_targets','audit')
save(pred,'panel mode site year cell obs moe','predictions')
r=save(rows,'panel mode site year model n pairs strict_pairs obs pred mae bias concord strict','years')
cols=['mae','bias','concord','strict']
m=r.groupby(['panel','mode','site','model'])[cols].mean()
m.to_csv(out/'mountains.csv')
u=m.groupby(['panel','mode','model']).mean()
u.to_csv(out/'summary.csv')
keys=['panel','mode','site','year','model']
q=pd.read_csv('prior52/years.csv').query("model in ['v12','v13','stable50','hier']").replace({'model':{'hier':'hier52'}})
assert np.allclose(r.set_index(keys).loc[q.set_index(keys).index,cols],q[cols],equal_nan=True)
joint=[]
for key,g in r.groupby(keys[:-1]):
    v=g.set_index('model')
    def win(ref):return v.loc['moe','mae']<v.loc[ref,'mae'] and v.loc['moe','concord']>v.loc[ref,'concord']
    joint.append([*key,win('v13'),win('stable50'),win('v13') and win('stable50'),win('equal')])
save(joint,'panel mode site year vs13 vs50 both vs_equal','joint')
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'moe53.tif').read_bytes()).hexdigest()+'  moe53.tif\n')
