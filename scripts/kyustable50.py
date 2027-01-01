from kyu49metrics import Path,pd,np,rio,score
from scipy.ndimage import gaussian_filter
import hashlib
out=Path('stable50');out.mkdir(exist_ok=True)
def read(p):return pd.read_csv(p+'/cells.csv')[['site','year','cell','elevation','obs']]
a=read('eval47')
b=pd.concat([read('re48/pool'),read('re48/b'),read('overlap48')])
c=read('held49/primary')
d=read('held49/limited')
data=pd.concat([a,b,c,d],ignore_index=True)
assert not data.duplicated(['site','year','cell']).any()
assert np.isfinite(data.obs).all()
records=[];pairs=[];weights=[];audits=[];pred=[]
names=['v12','v13','order49','stable_pairs','stable_terrain']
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
def center(f,g):
    v=f.copy()
    for k in np.unique(g):
        mask=g==k
        v[mask]-=v[mask].mean(axis=0)
    return v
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
with rio.open('map49/kyushu49.tif') as src,rio.open(next(Path('candidate').glob('*.tif'))) as geo:
    profile=src.profile.copy();profile.update(count=2,compress='deflate')
    with rio.open(out/'fixed50.tif','w',**profile) as dst:
        dst.descriptions=('V12','stable_terrain')
        dst.update_tags(status='research only',training='stage47 only',author='zuizui0223')
        for win in pd.read_csv('candidate/windows.csv').itertuples():
            site=win.site
            window=rio.windows.Window(win.col,win.row,201,201)
            base,v13,prev=src.read([1,2,4],window=window).astype(float).reshape(3,-1)
            z=geo.read(4,window=window).astype(float)
            ok=base>=0
            assert ok.sum()==win.valid
            mask=ok.reshape(z.shape)
            def smooth(s):return gaussian_filter(np.where(mask,z,0.),s)/np.maximum(gaussian_filter(mask.astype(float),s),1e-12)
            dy,dx=np.gradient(smooth(1))
            band=z.ravel()//50
            X=np.stack([base,z.ravel(),dx.ravel(),dy.ravel(),(z-smooth(5)).ravel(),(z-smooth(15)).ravel()],1)
            X[ok]=center(X[ok],band[ok])
            X[ok]/=np.maximum(X[ok].std(0),1e-8)
            X[~ok]=0
            t=data[data.site==site]
            sample=a[a.site==site]
            assert t.groupby('cell').elevation.agg(lambda x:x.max()-x.min()).max()<.01
            folds=[('fixed',sample,t[~t.year.isin(sample.year)])]
            folds.extend(('loyo',t[t.year!=year],t[t.year==year]) for year in sorted(t.year.unique()))
            for mode,train,test in folds:
                assert not set(train.year)&set(test.year) and train.year.nunique()>=2
                local,l,r,sign,eligible,num=observed(train,base)
                terr,w=terrain(train,base,X,ok,band)
                assert np.array_equal(np.sort(terr[ok]),np.sort(base[ok]))
                assert np.array_equal(np.sort(local[ok]),np.sort(base[ok]))
                if mode=='fixed':
                    dst.write(np.stack([base,terr]).reshape(2,201,201).astype('f'),window=window)
                for year,g in test.groupby('year'):
                    panel='all'
                    if mode=='fixed':
                        panel='previous' if ((b.site==site)&(b.year==year)).any() else ('limited' if site=='Kirishima' else 'primary')
                    ids=g.cell.to_numpy(int)
                    assert ok[ids].all()
                    y=np.full(base.size,np.nan);y[ids]=g.obs
                    delta=y[l]-y[r]
                    match=np.isfinite(delta)&(abs(delta)>1e-10)
                    pairs.append([mode,panel,site,year,eligible,len(l),num,match.sum(),int((delta*sign>0).sum()),100*np.mean(delta[match]*sign[match]>0) if match.any() else np.nan])
                    weights.append([mode,site,year,','.join(map(str,sorted(train.year.unique()))),*w])
                    audits.append([mode,site,year,100*base[ok].mean(),100*local[ok].mean(),100*terr[ok].mean(),(local[ids]!=base[ids]).sum(),(terr[ids]!=base[ids]).sum()])
                    fields=[base,v13,prev,local,terr]
                    for label,v in zip(names,fields):
                        if mode=='loyo' and label in ['v13','order49']:continue
                        records.append([mode,panel,site,year,label,*score(g,v[ids])])
                    for k in ids:pred.append([mode,panel,site,year,k,y[k],local[k],terr[k],base[k]])
with rio.open(out/'fixed50.tif') as ds:
    assert sum((ds.read(2,window=w)>=0).sum() for _,w in ds.block_windows(2))==107618
def save(x,cols,n):
    f=pd.DataFrame(x,columns=cols.split());f.to_csv(out/(n+'.csv'),index=False);return f
save(pred,'mode panel site year cell obs stable_pairs stable_terrain v12','predictions')
save(pairs,'mode panel site year eligible unanimous swaps test_pairs reproduced pct','pairs')
save(weights,'mode site test_year train_years v12 z east_gradient south_gradient relief500 relief1500','weights')
save(audits,'mode site year v12_mean pair_mean terrain_mean pair_cells_changed terrain_cells_changed','audit')
s=save(records,'mode panel site year model n pairs strict_pairs obs pred mae bias concord strict','years')
cols=['mae','bias','concord','strict']
m=s.groupby(['mode','panel','site','model'])[cols].mean()
m.to_csv(out/'mountains.csv')
u=m.groupby(['mode','panel','model']).mean()
u.to_csv(out/'summary.csv')
print(u.to_string())
(out/'SHA256SUMS').write_text(hashlib.sha256((out/'fixed50.tif').read_bytes()).hexdigest()+'  fixed50.tif\n')
