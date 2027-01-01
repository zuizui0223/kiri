from kyu49metrics import Path,pd,np,rio,score
from scipy.ndimage import gaussian_filter
import hashlib
out=Path('rank51');out.mkdir(exist_ok=True)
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
def fit(D):
    # Signed differences, each mountain contributes exactly the same weight.
    def fun(w):
        loss=.125*w@w
        grad=.25*w
        for x in D:
            s=x@w
            loss+=np.logaddexp(0,-s).mean()/len(D)
            grad-=x.T@expit(-s)/(len(x)*len(D))
        return loss,grad
    res=minimize(fun,np.zeros(D[0].shape[1]),jac=True,method='L-BFGS-B')
    assert res.success
    return res.x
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
        # Analog of the previous stable-terrain regression, refitted without held slopes.
        Z=center(np.c_[base[ok],F['X'][:,[0,1,2,4,5]]],band)
        Z/=np.maximum(Z.std(0),1e-8)
        B=center(Z[k],h//50);Y=center(q.values,h//50)
        tiles[site]=(win,ok,idx,band,base[ok],v13[ok],prev[ok],X,D,Z,B,Y)
    with rio.open(out/'rank51.tif','w',**profile) as dst:
        dst.descriptions=('v12','pair_year','pair_unseen_mountain')
        dst.update_tags(status='experimental',author='zuizui0223',season='May-Oct daytime')
        for site,(win,ok,idx,band,base,v13,prev,X,D,Z,B,Y) in tiles.items():
            mapped=[base]
            for mode in ['year','mountain_year']:
                use=[s for s in tiles if mode=='year' or s!=site]
                assert mode=='year' or site not in use
                models={'v12':base,'v13':v13,'stable50':prev}
                for p,name in [(6,'topo_pair'),(12,'full_pair')]:
                    beta=fit([tiles[s][8][:,:p] for s in use])
                    coef.extend([[site,mode,name,f,x] for f,x in zip(features,beta)])
                    models[name]=by_rank(base,X[:,:p]@beta,band)
                mapped.append(models['full_pair'])
                G=sum(tiles[s][-2].T@tiles[s][-2]/len(tiles[s][-2]) for s in use)/len(use)
                H=sum(tiles[s][-2].T@tiles[s][-1]/len(tiles[s][-2]) for s in use)/len(use)
                W=np.linalg.solve(G+.25*np.eye(G.shape[0]),H)
                wt=np.where((W>0).all(1),W.min(1),np.where((W<0).all(1),W.max(1),0))
                models['pooled_terrain']=by_rank(base,Z@wt,band)
                log.append([mode,site,','.join(use),sum(len(tiles[s][8]) for s in use),len(base),base.mean(),mapped[-1].mean(),np.count_nonzero(mapped[-1]!=base)])
                for panel,test in [('four',b),('two',c),('limited',d)]:
                    for yr,g in test[test.site==site].groupby('year'):
                        k=idx[g.cell.to_numpy(int)]
                        assert (k>=0).all()
                        for name,v in models.items():rows.append([panel,mode,site,yr,name,*score(g,v[k])])
                        pred.extend([[panel,mode,site,yr,cell,y,*[v[t] for v in models.values()]] for cell,y,t in zip(g.cell,g.obs,k)])
            buf=np.full((3,len(ok)),-9999,dtype='f')
            buf[:,ok]=np.stack(mapped)
            dst.write(buf.reshape(3,201,201),window=win)
with rio.open(out/'rank51.tif') as ds:
    for win,ok,idx,band,base,*_ in tiles.values():
        for v in ds.read(window=win).reshape(3,-1):
            assert np.array_equal(np.sort(v[ok]),np.sort(base))
    assert sum((ds.read(3,window=w)>=0).sum() for _,w in ds.block_windows(3))==107618
def save(t,cols,n):
    df=pd.DataFrame(t,columns=cols.split());df.to_csv(out/(n+'.csv'),index=False);return df
save(pred,'panel mode site year cell obs '+' '.join(models),'predictions')
save(log,'mode site training_sites n_pairs pixels mean12 mean51 changed','audit')
save(learn,'site first second cells same_band stable','teacher')
save(coef,'site mode model feature weight','coef')
r=save(rows,'panel mode site year model n pairs strict_pairs obs pred mae bias concord strict','years')
m=r.groupby(['panel','mode','site','model'])[['mae','bias','concord','strict']].mean()
m.to_csv(out/'mountains.csv')
summary=m.groupby(['panel','mode','model']).mean()
summary.to_csv(out/'summary.csv')
print(summary.to_string())
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'rank51.tif').read_bytes()).hexdigest()+'  rank51.tif\n')
