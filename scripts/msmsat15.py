"""LOMO, matched satellite and MSM slopes. Never fit a held-out mountain."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit,logit
import realfog10 as sat, realfog9 as r, cloudline as c
from sklearn.metrics import roc_auc_score
out=Path('report')
out.mkdir(exist_ok=True)
D=pd.read_pickle('r9/train.pkl')
P=pd.read_pickle('sf/sat.pkl')
D=D[D.cam.isin([58,59,60,68]) & D.t0.dt.hour.isin([9,12,15])].copy()
M=sat.attach(D,P)
assert not M.duplicated(['cam','t','pid']).any()
M['contact']=expit(-M.base/.2)
M['local']=M.e3-M.e15
M['touch']=M.contact*M.e3
M['wetcloud']=M.rh*M.e3
M['touch_local']=M.local*M.contact
M['obscured']=M.ice*M.low*M.contact
M['overlap']=M.contact*(1-M.notop)*expit(M.top/.15)
combined=list(dict.fromkeys(r.XB+sat.SATF))
extra=['contact','local','touch','wetcloud','touch_local','obscured','overlap']
assert np.isfinite(M[combined+extra+['D','seen']]).all().all()
assert set(M.cam)=={58,59,60,68}
print('DATA',M.groupby('cam').t.nunique().to_dict())
for model,features in [('matchedD',r.XB),('satellite',sat.SATF),('additive',combined),('joint',combined+extra)]:
    M[model]=np.nan
    for n in sorted(M.cam.unique()):
        train=M[M.cam!=n]
        mask=M.cam==n
        assert n not in set(train.cam)
        M.loc[mask,model]=sat.fit(train,features)(M[mask])
    assert M[model].between(0,1).all()
    print('FIT',model,flush=True)
X=M[M.t0.dt.month.between(5,10)].copy().reset_index(drop=True)
X['year']=X.t0.dt.year
X['month']=X.t0.dt.month
def allocate(keys,omit=None):
    # One common intercept per group. No observed labels in the adjustment.
    ids=X.groupby(keys).ngroup().to_numpy()
    p=X.D.to_numpy()
    eta=logit(np.clip(X.joint.to_numpy(),1e-9,1-1e-9))
    target=np.bincount(ids,weights=p)
    low=np.full(len(target),-40.)
    high=-low
    for _ in range(52):
        mid=(low+high)/2
        small=np.bincount(ids,weights=expit(eta+mid[ids]))<target
        low=np.where(small,mid,low)
        high=np.where(small,high,mid)
    result=expit(eta+mid[ids])
    drift=np.max(abs(np.bincount(ids,weights=result)-target)/np.bincount(ids))
    assert drift<1e-10
    audit.append(dict(group='/'.join(keys),omit=omit or 'none',n=len(target),max_drift=drift))
    return result
audit=[]
monthly=['cam','year','month']
X['redistributed']=allocate(monthly)
X['height_only']=allocate(['cam','t0'])
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
models=['D','matchedD','satellite','additive','joint','redistributed','height_only','v11']
def gradient(g,p):
    z=c.shape(g.assign(hid=g.seen,fog=g[p]))
    return z['fog_top']-z['fog_mid'],z['fog_slope']
rows=[]
for n,g in X.groupby('cam'):
    pm=g[g.t0.dt.hour==15]
    assert pm.t.nunique()>=10 and pm.h.nunique()>=3
    for p in ['seen']+models:
        contrast,slope=gradient(pm,p)
        daygap,dayslope=gradient(g,p)
        profile=100*pm.groupby('h')[[p]].mean().iloc[:,0]
        truth=100*pm.groupby('h').seen.mean()
        rows.append(dict(band_mae=(profile-truth).abs().mean(),site=r.NAME[n],model=p,n15=pm.t.nunique(),days=g.t0.dt.normalize().nunique(),
            auc=roc_auc_score(g.hid,g[p]),freq15=100*pm[p].mean(),contrast=contrast,slope=slope,daygap=daygap,dayslope=dayslope,
            change=100*(pm[p].mean()-g.loc[g.t0.dt.hour==9,p].mean())))
R=pd.DataFrame(rows)
R.to_csv(out/'per_site.csv',index=False)
E=[]
for p in models:
    v=R[R.model==p].set_index('site')
    ref=R[R.model=='seen'].set_index('site')
    errors=(v.drop(columns='model')-ref.drop(columns='model')).abs()
    errors['model']=p
    E.append(errors.reset_index())
E=pd.concat(E)
keys=['band_mae','freq15','contrast','slope','daygap','dayslope','change']
E[['site','model']+keys].to_csv(out/'errors.csv',index=False)
A=E.groupby('model')[keys].mean()
print('RESULT mean',A.to_string())
A.to_csv(out/'means.csv')
gain=E[E.model=='D'].set_index('site')[keys]-E[E.model=='redistributed'].set_index('site')[keys]
gain.to_csv(out/'gain.csv')
print('RESULT gain',gain.to_string())
import itertools
idx=np.array(list(itertools.product(range(4),repeat=4)))
pd.DataFrame(np.quantile(gain.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0),columns=keys).to_csv(out/'interval.csv')

assert np.allclose(A.loc['D','freq15'],A.loc['height_only','freq15'],atol=1e-9)

R.groupby('model').auc.mean().to_csv(out/'auc.csv')
for model in ['joint','redistributed','height_only']:
    gain=E[E.model=='D'].set_index('site')[keys]-E[E.model==model].set_index('site')[keys]
    gain.to_csv(out/f'gain_{model}.csv')
    print('RESULT',model,((gain.freq15>1e-8)&(gain.contrast>1e-8)).sum())
