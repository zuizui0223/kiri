from kyu49metrics import Path,pd,np,rio,score
from scipy.ndimage import gaussian_filter
import hashlib
out=Path('hier52');out.mkdir(exist_ok=True)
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

def fit(site,mask,lam):
    # MAP normal random slopes. Pair-average risk by mountain; keep original weight of each retained pair.
    use=[s for s in tiles if s!=site or mask.any()]
    dims=[1,2,3,6,7,8,9,10,11]
    def fun(w):
        common=w[:12]
        loss=.125*(common@common)
        grad=np.zeros_like(w);grad[:12]=.25*common
        for n,s in enumerate(use):
            D=tiles[s][8]
            x=D[mask] if s==site else D
            denom=len(D)*len(use)
            vec=common.copy()
            if lam is not None:
                sl=slice(12+9*n,21+9*n)
                vec[dims]+=w[sl]
                loss+=lam*.5*(w[sl]@w[sl])/len(use)
            z=x@vec
            loss+=np.logaddexp(0,-z).sum()/denom
            g=-x.T@expit(-z)/denom
            grad[:12]+=g
            if lam is not None:grad[sl]=(lam/len(use))*w[sl]+g[dims]
        return loss,grad
    result=minimize(fun,np.zeros(12+(9*len(use) if lam is not None else 0)),jac=True,method='L-BFGS-B',options={'gtol':1e-8,'ftol':1e-12})
    assert result.success,result.message
    dev=np.zeros(12)
    if site in use and lam is not None:
        j=12+9*use.index(site);dev[dims]=result.x[j:j+9]
    return result.x[:12],dev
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
    with rio.open(out/'hier52.tif','w',**profile) as dst:
        dst.descriptions=('v12','hier_year','hier_unseen_mountain')
        dst.update_tags(status='experimental',author='zuizui0223',season='May-Oct daytime')
        for site,(win,ok,idx,band,base,v13,prev,X,D,ends) in tiles.items():
            mapped=[base]
            tests=pd.concat([g[g.site==site] for g in (b,c,d)])
            ids=tests.cell.unique().astype(int)
            assert (idx[ids]>=0).all()
            for mode in ['year','mountain_year','block_year']:
                local=mode=='block_year'
                models={'v12':base,'v13':v13,'stable50':prev}
                for label in ['shared','hier','weak','strong']:models[label]=np.full_like(base,np.nan)
                for part in (np.unique(block(ids)) if local else [-1]):
                    target=ids[block(ids)==part] if local else ids
                    mask=np.full(len(D),mode=='year')
                    mind=np.nan
                    if local:
                        distances=((ends[:,:,None]//201-target//201)**2+(ends[:,:,None]%201-target%201)**2).min(axis=2)
                        mask=((distances>25)&(block(ends)!=part)).all(1)
                        if mask.any():
                            mind=np.sqrt(distances[mask].min())*100
                            assert mind>500
                    for label,lam in [('shared',None),('hier',.5),('weak',.125),('strong',2.)]:
                        common,dev=fit(site,mask,lam)
                        if not mask.any():assert not np.any(dev)
                        val=by_rank(base,X@(common+dev),band)
                        assert abs(val.mean()-base.mean())<1e-12
                        if local:models[label][idx[target]]=val[idx[target]]
                        else:models[label]=val
                        if label=='hier':
                            log.append([mode,site,part,len(target),len(D),mask.sum(),mind,base.mean(),val.mean()])
                            coef.extend([[mode,site,part,f,co,de] for f,co,de in zip(features,common,dev)])
                if not local:mapped.append(models['hier'])
                for panel,test in [('four',b),('two',c),('limited',d)]:
                    for yr,g in test[test.site==site].groupby('year'):
                        k=idx[g.cell.to_numpy(int)]
                        for name,v in models.items():
                            assert np.isfinite(v[k]).all()
                            rows.append([panel,mode,site,yr,name,*metrics(g,v[k],local)])
                        pred.extend([[panel,mode,site,yr,cell,y,*[v[t] for v in models.values()]] for cell,y,t in zip(g.cell,g.obs,k)])
            buf=np.full((3,len(ok)),-9999,dtype='f')
            buf[:,ok]=np.stack(mapped)
            dst.write(buf.reshape(3,201,201),window=win)
with rio.open(out/'hier52.tif') as ds:
    for win,ok,idx,band,base,*_ in tiles.values():
        for v in ds.read(window=win).reshape(3,-1):
            assert np.array_equal(np.sort(v[ok]),np.sort(base))
    assert sum((ds.read(3,window=w)>=0).sum() for _,w in ds.block_windows(3))==107618
def save(t,cols,n):
    df=pd.DataFrame(t,columns=cols.split());df.to_csv(out/(n+'.csv'),index=False);return df
save(pred,'panel mode site year cell obs '+' '.join(models),'predictions')
save(log,'mode site block n_eval total_local_pairs used_local_pairs min_distance_m mean12 mean52','audit')
save(learn,'site first second cells same_band stable','teacher')
save(coef,'mode site block feature common deviation','coef')
r=save(rows,'panel mode site year model n pairs strict_pairs obs pred mae bias concord strict','years')
m=r.groupby(['panel','mode','site','model'])[['mae','bias','concord','strict']].mean()
m.to_csv(out/'mountains.csv')
summary=m.groupby(['panel','mode','model']).mean()
summary.to_csv(out/'summary.csv')
print(summary.to_string())
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'hier52.tif').read_bytes()).hexdigest()+'  hier52.tif\n')

check=pd.read_csv('prior51/years.csv').query("model in ['v12','v13','stable50']")
keys=['panel','mode','site','year','model']
cols=['mae','concord','strict']
assert np.allclose(r.set_index(keys).loc[check.set_index(keys).index,cols],check[cols])
ref=r.set_index(keys)
stats=[]
for key,m in r.groupby(['panel','mode','site','year']):
    t=m.set_index('model')
    def better(n):
        return (t.loc['hier','mae']<t.loc[n,'mae']) and (t.loc['hier','concord']>t.loc[n,'concord'])
    stats.append([*key,better('v13'),better('stable50'),better('v13') and better('stable50'),better('shared')])
save(stats,'panel mode site year vs13 vs50 both vs_shared','joint')
