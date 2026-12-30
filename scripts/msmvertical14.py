"""Physical layer diagnostic on the frozen RF9 leave-one-mountain-out predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
import realfog9 as r, cloudline as c

out=Path('report')
out.mkdir(exist_ok=True)
D=pd.read_pickle('r9/train.pkl')
D=D[D.t0.dt.month.between(5,10)].copy()
files=sorted(Path('prof').rglob('part*.pkl'))
assert len(files)==16
P=pd.concat([pd.read_pickle(p) for p in files],ignore_index=True)
assert not P.duplicated(['cam','t0','p']).any()
assert (P.groupby(['cam','t0']).size()==16).all()
def profile(g):
    g=g[g.p*100<=g.sp].sort_values('z')
    z,T,p,q,lw=g[['z','T','p','q','lw']].to_numpy().T
    assert len(z)>=4 and (np.diff(z)>0).all()
    es=6.112*np.exp(17.67*(T-273.15)/(T-29.65))
    rh=p*q/(.622+.378*q)/es
    ii=np.flatnonzero((np.diff(T)>=.5)&(np.diff(q)<0)&(z[:-1]<3500))
    inv=z[ii[0]] if len(ii) else np.nan
    cloudy=(rh>=.9)&(lw>=1.e-6)&(z<=4000)
    found=np.flatnonzero(cloudy&(z<=3000))
    if not len(found):return np.nan,np.nan,inv,0.
    i=j=found[0]
    while j+1<len(z) and cloudy[j+1]:j+=1
    lower=(z[i-1]+z[i])/2 if i else z[0]-(z[1]-z[0])/2
    upper=(z[j]+z[j+1])/2 if j+1<len(z) else z[j]
    return lower,upper,inv,1000*lw[i:j+1].max()
layers=pd.DataFrame([(n,t,*profile(g)) for (n,t),g in P.groupby(['cam','t0'])],
                    columns=['cam','t0','lower','upper','inversion','peak_gkg'])
layers.to_csv(out/'layers.csv',index=False)
assert len(layers)==len(D[['cam','t0']].drop_duplicates())
X=D.merge(layers,on=['cam','t0'],validate='m:1')
assert len(X)==len(D) and set(X.cam)==set(r.NAME)
X['month']=X.t0.dt.month
X['year']=X.t0.dt.year
# Absolute heights in m. Taper sharp layer interfaces over roughly half a level.
X['base_m']=.5*(X.lower+X.h+1000*X.base)
inside=expit((X.h-X.base_m)/150)*expit((X.upper-X.h)/150)
X['layer']=(2*inside-1).fillna(0)
X['inv_cap']=(-expit((X.h-X.inversion)/150)*X.sea).fillna(0)
terms=['layer','inv_cap']
assert np.isfinite(X[terms]).all().all()
summary=layers.assign(cloud=layers.lower.notna(),inv=layers.inversion.notna(),pm=layers.t0.dt.hour==15).groupby(['cam','pm']).agg(n=('cam','size'),cloud=('cloud','sum'),inv=('inv','sum'),median_base=('lower','median'),median_top=('upper','median'),median_inv=('inversion','median'))
summary.to_csv(out/'support.csv')
def allocate(keys,omit=None):
    # One common intercept per group. No observed labels in the adjustment.
    ids=X.groupby(keys).ngroup().to_numpy()
    p=X.D.to_numpy()
    eta=logit(np.clip(p,1e-9,1-1e-9))+.5*X[[k for k in terms if k!=omit]].sum(axis=1).to_numpy()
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
for k in terms:X['omit_'+k]=allocate(monthly,k)
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
models=['D','redistributed','height_only']+['omit_'+k for k in terms]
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
            freq15=100*pm[p].mean(),contrast=contrast,slope=slope,daygap=daygap,dayslope=dayslope,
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
idx=np.array(list(itertools.product(range(5),repeat=5)))
pd.DataFrame(np.quantile(gain.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0),columns=keys).to_csv(out/'interval.csv')

assert np.allclose(A.loc['D','freq15'],A.loc['height_only','freq15'],atol=1e-9)
