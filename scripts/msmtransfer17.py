import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit,logit
import realfog10 as sat, realfog9 as r, cloudline as c
from sklearn.metrics import roc_auc_score
out=Path('report')
out.mkdir(exist_ok=True)
D=pd.read_pickle('r9/train.pkl')
P=pd.read_pickle('sf/sat.pkl')

full=D.copy()
D=D[D.cam.isin([58,59,60,68]) & D.t0.dt.hour.isin([9,12,15])].copy()
M=sat.attach(D,P)
assert not M.duplicated(['cam','t','pid']).any()

def augment(M):
    M['contact']=expit(-M.base/.2)
    M['local']=M.e3-M.e15
    M['touch']=M.contact*M.e3
    M['wetcloud']=M.rh*M.e3
    M['touch_local']=M.local*M.contact
    M['obscured']=M.ice*M.low*M.contact
    M['overlap']=M.contact*(1-M.notop)*expit(M.top/.15)
    return M
combined=list(dict.fromkeys(r.XB+sat.SATF))
extra=['contact','local','touch','wetcloud','touch_local','obscured','overlap']

E=pd.read_pickle('eye/eye.pkl')
E=E[E.t0.dt.month.between(5,10) & (E.t0.dt.hour==15)].copy()
print('DATA eye',E.groupby('cam').t.nunique().to_dict())
assert set(E.cam)=={80,93,74} and not set(E.cam)&set(full.cam)
# Operational inputs only. In eye.pkl "base" is an earlier prediction.
cols=['cam','t','t0','h','sec','p0','v11']+sat.SATF[2:]
obs=E[['cam','t','sec','h','seen']]
key=['cam','t','sec','h']
assert not obs.duplicated(key).any()
X=r.join(E[cols].copy(),pd.read_pickle('ms/msm.pkl'))
X=augment(X)
M=augment(M)
assert np.isfinite(X[combined+extra]).all().all()
X['D']=r.fit(full,'D')(X)
X['joint']=sat.fit(M,combined+extra)(X)
X['matched']=r.fit(M,'D')(X)
assert set(X.cam)==set(E.cam)
X=X.merge(obs,on=key,validate='1:1')
X['pid']=X.sec*100+(X.h-25)//50
rows=[]
samples=[]
for n,g in X.groupby('cam'):
    u=g.groupby('pid').agg(h=('h','first'),seen=('seen','mean'),D=('D','mean'),v11=('v11','mean'),joint=('joint','mean'),matched=('matched','mean'),cnt=('t','size'))
    assert u.h.nunique()>=3
    shift=g.joint.mean()-g.D.mean()
    u['fixed']=u.D+shift
    assert u.fixed.between(0,1).all(),(n,u.fixed.min(),u.fixed.max())
    assert abs(np.average(u.fixed,weights=u.cnt)-g.joint.mean())<1e-10
    samples.append(u.assign(site=r.SITE[n][0]).reset_index())
    for k in ['seen','D','joint','fixed','matched','v11']:
        z=c.shape(u.reset_index().assign(hid=u.seen.values,fog=u[k].values))
        rows.append(dict(site=r.SITE[n][0],model=k,available=E[E.cam==n].t.nunique(),photos=g.t.nunique(),patches=len(u),
            freq=100*np.average(u[k],weights=u.cnt),gap=z['fog_top']-z['fog_mid'],patch=100*(u[k]-u.seen).abs().mean(),
            band=100*(u[k]-u.seen).groupby(u.h).mean().abs().mean()))
R=pd.DataFrame(rows).set_index('site')
R.to_csv(out/'sites.csv')
pd.concat(samples).to_csv(out/'patches.csv',index=False)
K=['freq','gap','patch','band']
E=pd.concat([(R[R.model==k][K]-R[R.model=='seen'][K]).abs().assign(model=k) for k in ['D','joint','fixed','matched','v11']])
E.to_csv(out/'errors.csv')
A=E.groupby('model')[K].mean()
print('RESULT',A)
A.to_csv(out/'means.csv')
import itertools
idx=np.array(list(itertools.product(range(3),repeat=3)))
gain=E[E.model=='D'][K]-E[E.model=='fixed'][K]
assert gain.gap.abs().max()<1e-8
gain.to_csv(out/'gain.csv')
pd.DataFrame(np.quantile(gain.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0),columns=K).to_csv(out/'interval.csv')
print('RESULT',gain)
