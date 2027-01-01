from kyu49metrics import *
from scipy.ndimage import gaussian_filter
from scipy.special import expit,logit
import hashlib
out=Path('map49');out.mkdir(exist_ok=True)
train=pd.read_csv('eval47/cells.csv')
def shift(p,target):
    if abs(p.mean()-target)<1e-11:return p.copy()
    l=logit(np.clip(p,1e-9,1-1e-9))
    lo,hi=-40.,40.
    for _ in range(48):
        mid=(lo+hi)/2
        if expit(l+mid).mean()<target:lo=mid
        else:hi=mid
    q=expit(l+mid)
    assert abs(q.mean()-target)<1e-9
    return q
choices=[];audit=[]
with rio.open(next(Path('candidate').glob('*.tif'))) as src:
    profile=src.profile.copy();profile.update(count=5,compress='deflate',BIGTIFF='IF_SAFER')
    with rio.open(out/'kyushu49.tif','w',**profile) as dst:
        dst.descriptions=('v12','v13','mean_only','order_only','integrated')
        for w in pd.read_csv('candidate/windows.csv').itertuples():
            win=rio.windows.Window(w.col,w.row,201,201)
            c,b,region,z=src.read(window=win).astype(float)
            ok=region==w.id
            assert ok.sum()==w.valid
            base=b[ok];cand=c[ok];mu=base.mean()
            relief=z[ok]-gaussian_filter(np.where(ok,z,0.),5)[ok]/gaussian_filter(ok.astype(float),5)[ok]
            idx=np.full(ok.size,-1,int);idx[np.flatnonzero(ok)]=np.arange(ok.sum())
            groups=list(train[train.site==w.site].groupby('year'))
            assert len(groups)==2
            for year,g in groups:
                k=idx[g.cell.to_numpy(int)]
                assert (k>=0).all() and np.allclose(base[k],g.v12) and np.allclose(cand[k],g.candidate)
            targets={'v12':mu,'v13':cand.mean(),**{str(i):mu+i/100 for i in [-2,2,-4,4]}}
            fields={'v12':base,'v13':shift(cand,mu)}
            fields['half']=(base+fields['v13'])/2
            for sign,name in [(1,'ridge'),(-1,'valley')]:
                fields[name]=shift(np.clip(base+sign*relief*.0001,1e-7,1-1e-7),mu)
            def metric(v,col):
                return np.mean([abs(score(g,v[idx[g.cell.to_numpy(int)]])[col]) for _,g in groups])
            means={k:metric(shift(base,t),6) for k,t in targets.items()}
            ranks={k:metric(v,7) for k,v in fields.items()}
            for name,values in [('mean',means),('order',ranks)]:
                audit.extend([[w.site,name,k,x] for k,x in values.items()])
            m=min(means,key=lambda k:round(means[k],7))
            r=max(ranks,key=lambda k:round(ranks[k],7))
            maps=np.stack([base,cand,shift(base,targets[m]),fields[r],shift(fields[r],targets[m])])
            buf=np.full((5,201,201),-9999,dtype='float32')
            buf[:,ok]=maps
            dst.write(buf,window=win)
            choices.append([w.site,','.join(str(y) for y,_ in groups),m,r,*list(maps.mean(1)*100),means[m],ranks[r]])
        dst.update_tags(author='zuizui0223',status='research only',season='May-Oct daytime',resolution='100m grid')
with rio.open(out/'kyushu49.tif') as ds:
    assert sum(np.count_nonzero(ds.read(1,window=w)!=-9999) for _,w in ds.block_windows(1))==107618
pd.DataFrame(choices,columns='site years mean_rule order_rule v12 v13 mean_only order_only integrated train_abs_bias train_rank'.split()).to_csv(out/'choices.csv',index=False)
pd.DataFrame(audit,columns='site stage rule train_metric'.split()).to_csv(out/'selection.csv',index=False)
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'kyushu49.tif').read_bytes()).hexdigest()+'  kyushu49.tif\n')
print('DATA',choices)
