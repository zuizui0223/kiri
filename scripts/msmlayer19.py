"""Fixed 2x2 comparison of mean calibration and afternoon immersion profiles."""
import numpy as np,pandas as pd
from pathlib import Path
from scipy.special import expit
import realfog9 as r, realfog10 as sat, cloudline as c
from realfog6 import ramp
out=Path('report')
out.mkdir(exist_ok=True)
for n,nm in [(99,'Hiruzen'),(100,'Daisenji')]:
    r.SITE[n]=(nm,*c.VIEW[n][:2])
full=pd.read_pickle('r9/train.pkl')
M=sat.attach(full[full.cam.isin([58,59,60,68])&full.t0.dt.hour.isin([9,12,15])].copy(),pd.read_pickle('sf/sat.pkl'))
E=pd.read_pickle('eye/eye.pkl')
E['pid']=E.sec*100+(E.h-25)//50
R=pd.concat([pd.read_pickle(f'r12/rows{n}.pkl') for n in (99,100)])
R['p0']=r.si(r.lo(R.v11)-ramp(R.zm.to_numpy(float),'c'))
key=['cam','t','pid']
cols=key+['t0','h','p0','seen']
allrows=pd.concat([E[cols],R[cols]],ignore_index=True)
allrows=allrows[allrows.t0.dt.month.between(5,10)&(allrows.t0.dt.hour==15)&(allrows.t0.dt.year>=2016)]
assert not allrows.duplicated(key).any()
obs=allrows[key+['seen']]
S=pd.concat([pd.read_pickle('ms/msm.pkl')]+[pd.read_pickle(p) for p in Path('weather').glob('*.pkl')],ignore_index=True)
import sys
new_run=sys.argv[1]=='new'
wanted={99,100} if new_run else {74,80,93}
X=r.join(allrows[allrows.cam.isin(wanted)].drop(columns='seen'),S)
assert set(X.cam)==wanted

P=pd.concat([pd.read_pickle(p)[['cam','t0','p','z','T','q','lw','sp']] for p in Path('prof').rglob('part*.pkl')],ignore_index=True)
P=P[P.cam.isin(wanted)]
assert not P.duplicated(['cam','t0','p']).any()
assert np.isfinite(P[['z','T','q','lw','sp']]).all().all()
def bounds(g):
    assert len(g)==16
    g=g[g.p*100<=g.sp].sort_values('z')
    z,T,p,q,w=g[['z','T','p','q','lw']].to_numpy().T
    assert len(z)>=2 and (np.diff(z)>0).all()
    es=6.112*np.exp(17.67*(T-273.15)/(T-29.65))
    cloud=(p*q/(.622+.378*q)/es>=.90)&(w>=1e-6)
    edges=np.r_[z[0]-(z[1]-z[0])/2,(z[1:]+z[:-1])/2,z[-1]+(z[-1]-z[-2])/2]
    starts=np.flatnonzero(cloud & ~np.r_[False,cloud[:-1]])
    ends=np.flatnonzero(cloud & ~np.r_[cloud[1:],False])
    return [(edges[i],edges[j+1]) for i,j in zip(starts,ends) if z[i]<=3000]
layers={(n,t):bounds(g) for (n,t),g in P.groupby(['cam','t0'])}
pd.DataFrame([(n,t,j,b,h) for (n,t),v in layers.items() for j,(b,h) in enumerate(v or [(np.nan,np.nan)])],columns=['cam','time_jst','layer','base_m','top_m']).to_csv(out/'bounds.csv',index=False)
models=['D','mean_only','redistribute','both','instant_D','instant_both','raw']
bands=[]
daily=[]
def gap(u,k):
    hs=np.sort(u.h.unique())
    mid=hs[len(hs)//3:max(len(hs)//3+1,2*len(hs)//3)]
    return 100*(u.loc[u.h.isin(hs[-2:]),k].mean()-u.loc[u.h.isin(mid),k].mean())
pred=[]
audit=[]
for new in [new_run]:
    train=full[full.cam!=68] if new else full
    matched=M[M.cam!=68] if new else M
    A=X[X.cam.isin([99,100])==new].copy()
    assert not set(A.cam)&set(train.cam)
    A['D']=r.fit(train,'D')(A)
    A['matched']=r.fit(matched,'D')(A)
    for n,g in A.groupby('cam'):
        g=g.copy()

        site=r.SITE[n][0]
        times=sorted(pd.to_datetime(g.t0.unique()))
        assert len(times)=={74:13,80:15,93:14,99:128,100:192}[n]
        heights=np.sort(g.h.unique())
        inside=np.zeros((len(times),7,len(heights)))
        for j,t in enumerate(times):
            for k in range(7):
                for b,h in layers[n,t+pd.Timedelta(hours=k-3)]:
                    inside[j,k,(heights>=b)&(heights<h)]=1
        hours=inside[:,1:-1].sum(axis=1)+.5*(inside[:,0]+inside[:,-1])
        for i,t in enumerate(times):
            daily.extend((site,t.date(),z,hh,flag) for z,hh,flag in zip(heights,hours[i],inside[i,3]))
        u=g.groupby('pid')[['h','D']].mean()
        u['count']=g.groupby('pid').size()
        avg=lambda x:np.average(x,weights=u['count'])
        mu=avg(u.D)
        target=g.matched.mean()
        u['mean_only']=u.D+(target-mu)
        u['raw']=u.h.map(dict(zip(heights,hours.mean(axis=0)/6)))
        scales=[]
        for vals,left,right in [(u.raw,'redistribute','both'),(u.h.map(dict(zip(heights,inside[:,3].mean(axis=0)))),'instant_D','instant_both')]:
            d=vals-avg(vals)
            scale=min(1.,min(mu,target)/max(1e-12,-d.min()),(1-max(mu,target))/max(1e-12,d.max()))
            scales.append(scale)
            u[left]=mu+scale*d
            u[right]=target+scale*d
        assert u[models].min().min()>=-1e-10 and u[models].max().max()<=1+1e-10
        drift=max(abs(avg(u[k])-(mu if k in ['D','redistribute','instant_D'] else target)) for k in models[:-1])
        assert drift<1e-10
        for l,rgt in [('D','mean_only'),('redistribute','both'),('instant_D','instant_both')]:
            assert abs(gap(u,l)-gap(u,rgt))<1e-8
        for h,hh,q in zip(heights,hours.mean(axis=0),inside[:,3].mean(axis=0)):
            bands.append((site,h,len(times),hh,hh/6,q))
        audit.append(dict(cam=n,site=site,photos=len(times),hours=7*len(times),mean_D=100*mu,mean_MSM=100*target,scale=scales[0],instant_scale=scales[1],drift=drift))
        pred.append(u.reset_index().assign(cam=n))
pd.DataFrame(bands,columns=['site','h','days','hours_in_6','fraction','fraction15']).to_csv(out/'bands.csv',index=False)
pd.DataFrame(daily,columns=['site','date','h','hours_in_6','inside15']).to_csv(out/'daily.csv',index=False)
B=pd.concat(pred,ignore_index=True)
B.to_csv(out/'predictions.csv',index=False)
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
print('DATA',audit)
ref=X[key].merge(obs,on=key,validate='1:1').groupby(['cam','pid']).seen.mean()
B=B.join(ref,on=['cam','pid'])
assert B.seen.notna().all()
rows=[]
for n,g in B.groupby('cam'):
    for k in ['seen']+models:
        rows.append(dict(site=r.SITE[n][0],model=k,freq=100*np.average(g[k],weights=g['count']),contrast=gap(g,k),patch=100*(g[k]-g.seen).abs().mean(),reverse=gap(g,k)<0))
Q=pd.DataFrame(rows).set_index('site')
Q.to_csv(out/'sites.csv')
K=['freq','contrast','patch']
err=pd.concat([(Q[Q.model==k][K]-Q[Q.model=='seen'][K]).abs().assign(model=k) for k in models])
err.to_csv(out/'errors.csv')

gain=pd.concat([(err[err.model=='D'][K]-err[err.model==k][K]).assign(model=k) for k in models[1:]])
gain['both_improved']=(gain.freq>1e-8)&(gain.contrast>1e-8)
gain.to_csv(out/'gain.csv')
print('RESULT',gain)
err.groupby('model')[K].mean().to_csv(out/'means.csv')
B.to_csv(out/'scored.csv',index=False)
