"""RF9 replay and prespecified physics extension, leave one mountain out."""
import numpy as np
import pandas as pd
from pathlib import Path
import realfog9 as r
import cloudline as c
from scipy.special import expit
out=Path('report')
out.mkdir(exist_ok=True)
D=pd.read_pickle('ref/photo.pkl')
T=pd.read_csv('ref/terrain.csv')
files=sorted(Path('ms').rglob('*.pkl'))
S=pd.concat([pd.read_pickle(p) for p in files],ignore_index=True)
S=S[S.k==0].copy()
assert not S.duplicated(['no','t']).any()
S=S.merge(T,left_on='no',right_on='cam',validate='m:1').drop(columns='cam')
S=S.sort_values(['no','t'])
a=np.radians(S.wind_direction_10m)
speed=S.wind_speed_10m
S['lift']=np.maximum(0,-speed*(np.sin(a)*S.gx+np.cos(a)*S.gy))
k=np.rint(np.nan_to_num(a)*8/np.pi).astype(int)%16
ocean=S[['sea'+str(j) for j in range(16)]].to_numpy()
S['onshore']=speed*(ocean[np.arange(len(k)),k]-ocean[np.arange(len(k)),(k+8)%16])
local=S.t+pd.Timedelta('9h')
S['date']=local.dt.normalize()
morning=S[local.dt.hour.between(5,8)].groupby(['no','date']).onshore.mean().rename('am')
for v in ['temperature_2m','dew_point_2m']:
    S=S.join(S[local.dt.hour.between(5,8)].groupby(['no','date'])[v].mean().rename(v+'_am'),on=['no','date'])
S=S.join(morning,on=['no','date'])
S['breeze']=np.minimum(S.onshore.clip(lower=0),(S.onshore-S.am).clip(lower=0))
S['heat']=S.groupby('no').shortwave_radiation.transform(lambda z:z.rolling(3,min_periods=3).mean())/1000
S.loc[(S.t-S.groupby('no').t.shift(2))!=pd.Timedelta('2h'),'heat']=np.nan
S.groupby(['no',S.t.dt.year.rename('year')])[['temperature_2m','heat','lift','breeze']].count().to_csv(out/'coverage.csv')
M=r.join(D,S)
M['contact']=expit(-M.base/.2)
M['humid_lift']=M.lift*M.contact
M['thermal']=M.heat*M.contact
M['drying']=M.heat*(1-M.rh)
M['marine']=M.breeze*M.contact
M['alt_lift']=M.z*M.humid_lift
base=r.XB.copy()
extra=['lift','humid_lift','heat','thermal','drying','breeze','marine','alt_lift']
M=M[np.isfinite(M[base+['seen','v11','h']]).all(axis=1)].copy()
assert set(M.cam)==set(r.NAME)
def predict(df,kind,features):
    r.XB=features
    y=pd.Series(np.nan,index=df.index)
    for n in r.NAME:
        tr=df.cam!=n
        assert n not in set(df.loc[tr,'cam'])
        y.loc[~tr]=r.fit(df[tr],kind)(df[~tr])
    assert y.between(0,1).all()
    return y
M['D']=predict(M,'D',base)
X=M[M.t0.dt.month.between(5,10)&np.isfinite(M[extra+['temperature_2m_am','dew_point_2m_am']]).all(axis=1)].copy().reset_index(drop=True)
X['month']=X.t0.dt.month
X['year']=X.t0.dt.year
assert set(X.cam)==set(r.NAME)
# Predefined signed proxies: scale wind, energy and thermodynamic changes to 0..1.
unit=lambda z:np.clip(z,0,1)
rise=unit(X.lift/.5)
near=X.contact
heat=unit(X.heat/.8)
wind=unit(X.breeze/4)
wet=unit((X.dew_point_2m-X.dew_point_2m_am)/3)
warm=unit((X.temperature_2m-X.temperature_2m_am)/6)
# Cool onshore flow with weak surface warming despite insolation; penalize elevated bands.
above=expit((X.h-X.zs-350)/200)
X['upslope']=rise*near*X.rh
X['solar']=heat*(near*X.rh-(1-X.rh))
X['wetting']=wind*wet*near
X['cap']= -unit(X.onshore/5)*heat*(1-warm)*above
terms=['upslope','solar','wetting','cap']
assert np.isfinite(X[terms]).all().all()
X.groupby('cam')[terms].mean().to_csv(out/'terms.csv')
from scipy.special import logit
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

assert np.allclose(A.loc['D',['freq15','contrast']],[5.72688865,1.33337272],atol=1e-5)
assert np.allclose(A.loc['D','freq15'],A.loc['height_only','freq15'],atol=1e-9)
