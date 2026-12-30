"""Predict afternoon upper-slope suppression before joining reference photographs."""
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
G=pd.read_pickle(c.G1('land/**/jp.pkl'))
Y=46-(G.i.astype(float)+.5)*.005
Z=122+(G.j.astype(float)+.5)*.005
P=pd.concat([pd.read_pickle(p) for p in Path('prof').rglob('part*.pkl')])
assert not P.duplicated(['cam','t0','p']).any()
def profile(g):
    a=g.iloc[0]
    g=g[g.p*100<=g.sp].sort_values('z')
    z,T,p,q,w=g[['z','T','p','q','lw']].to_numpy().T
    es=6.112*np.exp(17.67*(T-273.15)/(T-29.65))
    cloud=(p*q/(.622+.378*q)/es>=.90)&(w>=1e-6)
    wind=-(a.uw*a.east+a.vw*a.north)/np.hypot(a.east,a.north)
    top=inv=np.nan
    if (cloud&(z<=3000)).any():
        i=np.flatnonzero(cloud)[0]
        while i+1<len(z) and cloud[i+1]:i+=1
        if i+1<len(z):
            top=(z[i]+z[i+1])/2
            levels=((z[:-1]+z[1:])/2)[(np.diff(T)>=.5)&(np.diff(q)<0)]
            if len(levels):inv=levels[np.argmin(abs(levels-top))]
    return dict(top=top,inv=inv,onshore=wind,bl=a.bl,offshore_km=np.hypot(a.east,a.north))
L=pd.DataFrame([dict(cam=n,t0=t,**profile(g)) for (n,t),g in P.groupby(['cam','t0'])])
L['marine']=(L.onshore>=1)&((L.bl-L.top).abs()<=500)
L['inversion']=(L.inv-L.top).abs()<=500
L.to_csv(out/'layers.csv',index=False)
X=X.merge(L,on=['cam','t0'],how='left',indicator=True,validate='m:1')
assert X._merge.eq('both').all()
models=['D','fixed','cap','inv_only','sea_only','top_only']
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
        y,x=r.centre(n,c.POS)
        radius=c.VIEW[n][2]
        hmax=G.z[np.hypot((Y-y)*111200,(Z-x)*111320*np.cos(np.deg2rad(y)))<=radius].max()
        summit=max(g.h.max(),hmax)
        m,i=g.marine,g.inversion
        cap=(g.top+g.bl.where(m,0)+g.inv.where(i,0))/(1+m.astype(int)+i.astype(int))
        for k,b in {'cap':cap.where(m|i),'inv_only':((g.top+g.inv)/2).where(i),'sea_only':((g.top+g.bl)/2).where(m),'top_only':g.top}.items():
            g[k]=g.D*np.where(b<summit,expit((b-g.h)/150),1.)
        g['fixed']=g.D
        u=g.groupby('pid')[['h']+models].mean()
        u['count']=g.groupby('pid').size()
        target=g.matched.mean()
        scales=[]
        for k in models[1:]:
            d=u[k]-np.average(u[k],weights=u['count'])
            scale=min(1.,target/max(1e-12,-d.min()),(1-target)/max(1e-12,d.max()))
            u[k]=target+scale*d
            scales.append(scale)
            assert abs(np.average(u[k],weights=u['count'])-target)<1e-10
        assert abs(gap(u,'D')-gap(u,'fixed'))<1e-8
        audit.append(dict(cam=n,site=r.SITE[n][0],available=allrows[allrows.cam==n].t.nunique(),used=g.t.nunique(),summit=summit,highest=g.h.max(),offshore=g.offshore_km.mean(),cloud=g[g.top.notna()].t.nunique(),marine=g[m].t.nunique(),inv=g[i].t.nunique(),active=g[(m|i)&(cap<summit)].t.nunique(),target=100*target,min_scale=min(scales),reverse=gap(u,'cap')<0))
        pred.append(u.reset_index().assign(cam=n))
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
gain=err[err.model=='D'][K]-err[err.model=='cap'][K]
gain['both']=(gain.freq>1e-8)&(gain.contrast>1e-8)
gain.to_csv(out/'gain.csv')
print('RESULT',gain)
pd.concat([err[err.index.isin(names)].groupby('model')[K].mean().assign(group=group) for group,names in [('previous',['Rausu','Hotaka','Bandai']),('new',['Hiruzen','Daisenji']),('without_Rausu',['Hotaka','Bandai','Hiruzen','Daisenji'])]]).to_csv(out/'means.csv')
