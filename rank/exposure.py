from spatial import data,nn,features,haversine_distances,StandardScaler
import numpy as np,pandas as pd,glob
from scipy.stats import spearmanr

# 90 m grid, north at top. Fit local plane for each of two terrain radii.
x,y=np.meshgrid(np.arange(-48,49)*90.,np.arange(48,-49,-1)*90.)
terrain={}
for p in sorted(glob.glob('input/*/wide*.npz')):
 with np.load(p) as a:
    for sid,h in zip(a['station'],a['values']):
        assert sid not in terrain
        t=[]
        for r in (1440,4050):
            m=(x*x+y*y<=r*r)&np.isfinite(h)
            if m.sum()<.8*(x*x+y*y<=r*r).sum():
                t.append((np.nan,)*3)
                continue
            gx,gy,_=np.linalg.lstsq(np.c_[x[m],y[m],np.ones(m.sum())],h[m],rcond=None)[0]
            t.append((gx,gy,float(h[m].std())))
        terrain[sid]=t
def augment(v):
 rows=[]
 for sid,d in v.groupby('STATION'):
    row={'STATION':sid}
    for j,(gx,gy,sd) in enumerate(terrain[sid]):
        row[f'relief{j}']=np.log1p(sd)
        row[f'slope{j}']=np.log1p(100*np.hypot(gx,gy))
        for name,u,w in [('actual',gx,gy),('cross',-gy,gx)]:
            lift=d.u10*u+d.v10*w
            row[f'{name}{j}mean']=np.arcsinh(100*lift.mean())
            row[f'{name}{j}up']=np.log1p(100*lift.clip(lower=0).mean())
            row[f'{name}{j}wet']=np.log1p(100*(lift.clip(lower=0)*d.surface_rh_water.ge(.9)).mean())
    rows.append(row)
 return pd.DataFrame(rows).set_index('STATION')
train=data('regional',16618562655,augment)
prior=pd.read_csv('predictions.csv',dtype={'STATION':str})
pred=[]
for src,k in [('regionaltest',16620115927),('globaltest',16611130362)]:
 test=data(src,k,augment)
 coord=lambda f:np.radians(f[['LATITUDE','LONGITUDE']].values)
 dist=haversine_distances(coord(train),coord(test)).min(1)*6371
 pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
 for reg in ['day','night']:
    tr=pool[pool.regime==reg];te=test[test.regime==reg].copy()
    assert not set(tr.STATION)&set(te.STATION)
    p=prior[(prior.panel==src)&(prior.regime==reg)].set_index('STATION').loc[te.STATION]
    assert (p.train_n==len(tr)).all()
    np.testing.assert_allclose(te.obs,p.obs)
    y=np.log(tr.obs.to_numpy()+.001)
    z=(y-y.mean())/y.std()
    te['panel']=src
    static=[c for c in tr if c.startswith(('relief','slope'))]
    print(src,reg,len(te),te[static].isna().any(axis=1).sum(),tr[static].isna().any(axis=1).sum(),flush=True)
    for name in ['pair','static','cross','actual']:
        f=features+([] if name=='pair' else static)+[c for c in tr if name in ('actual','cross') and c.startswith(name)]
        med=tr[f].median()
        scale=StandardScaler().fit(tr[f].fillna(med))
        X,T=[scale.transform(u[f].fillna(med)).clip(-4,4) for u in (tr,te)]
        te[name]=np.mean([nn(X,z,T,1,s) for s in range(8)],0)
    np.testing.assert_allclose(te.pair,p.pair,atol=1e-7)
    pred.append(te)
    print([round(float(spearmanr(te.obs,te[m]).statistic),3) for m in ['pair','static','cross','actual']],flush=True)
df=pd.concat(pred,ignore_index=True)
assert len(df)==len(prior)==475 and df.STATION.nunique()==247
df[['panel','regime','STATION','transfer_block','ELEVATION','obs','pair','static','cross','actual']].to_csv('exposure.csv',index=False)
