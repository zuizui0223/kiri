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
gates=[]
for kind in ['v11','A','B','C','D']:
    if kind=='D':M[kind]=(M.B+M.C)/2
    elif kind!='v11':M[kind]=predict(M,kind,base)
    q=r.score(M,kind)
    gates.append(dict(model=kind,**r.gates(q)))
    q.to_csv(out/f'gate_{kind}.csv')
    print('RESULT stage9',gates[-1],flush=True)
pd.DataFrame(gates).to_csv(out/'stage9.csv',index=False)
X=M[np.isfinite(M[extra]).all(axis=1)].copy()
assert set(X.cam)==set(r.NAME)
X['physics']=predict(X,'D',base+extra)
X['matchedD']=predict(X,'D',base)
X=X[X.t0.dt.month.between(5,10)].copy()
def gradient(g,p):
    z=c.shape(g.assign(hid=g.seen,fog=g[p]))
    return z['fog_top']-z['fog_mid'],z['fog_slope']
rows=[]
for n,g in X.groupby('cam'):
    pm=g[g.t0.dt.hour==15]
    assert pm.t.nunique()>=10 and pm.h.nunique()>=3
    for p in ['seen','v11','D','matchedD','physics']:
        contrast,slope=gradient(pm,p)
        daygap,dayslope=gradient(g,p)
        rows.append(dict(site=r.NAME[n],model=p,n15=pm.t.nunique(),days=g.t0.dt.normalize().nunique(),
            freq15=100*pm[p].mean(),contrast=contrast,slope=slope,daygap=daygap,dayslope=dayslope,
            change=100*(pm[p].mean()-g.loc[g.t0.dt.hour==9,p].mean())))
R=pd.DataFrame(rows)
R.to_csv(out/'per_site.csv',index=False)
E=[]
for p in ['v11','D','matchedD','physics']:
    v=R[R.model==p].set_index('site')
    ref=R[R.model=='seen'].set_index('site')
    errors=(v.drop(columns='model')-ref.drop(columns='model')).abs()
    errors['model']=p
    E.append(errors.reset_index())
E=pd.concat(E)
keys=['freq15','contrast','slope','daygap','dayslope','change']
E[['site','model']+keys].to_csv(out/'errors.csv',index=False)
A=E.groupby('model')[keys].mean()
print('RESULT mean',A.to_string())
A.to_csv(out/'means.csv')
gain=E[E.model=='v11'].set_index('site')[keys]-E[E.model=='physics'].set_index('site')[keys]
gain.to_csv(out/'gain.csv')
print('RESULT gain',gain.to_string())
import itertools
idx=np.array(list(itertools.product(range(5),repeat=5)))
pd.DataFrame(np.quantile(gain.to_numpy()[idx].mean(axis=1),[.025,.975],axis=0),columns=keys).to_csv(out/'interval.csv')
