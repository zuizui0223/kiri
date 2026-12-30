"""Mountain-specific May–October calibration with nested year exclusion."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('byhill')
out.mkdir(exist_ok=True)
X=pd.read_csv('docs/kyumarine27/predictions.csv')
P=pd.read_csv('docs/kyumarine27/pairs.csv')
terrain=pd.read_csv('docs/kyushu02/patch.csv')
X=X.merge(terrain[['cam','pid','hour','north','east','steep','rel']],on=['cam','pid','hour'],validate='1:1')
M=pd.read_pickle(next(Path('r14').rglob('ten.pkl')))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])]
M=M.assign(hour=M.t0.dt.hour)
assert len(X)==330 and len(P)==31
scores=[]; rows=[]; pairs=[]; decisions=[]
for site,g in X.groupby('site'):
    cam=g.cam.iloc[0]
    g=g.sort_values(['h','pid','hour']).reset_index(drop=True)
    obs=M[M.cam==cam].copy()
    years=sorted(obs.t0.dt.year.unique())
    Y={}; W={}
    for y in years:
        d=obs[obs.t0.dt.year==y]
        Y[y]=d.groupby(['pid','hour']).seen.mean().reindex(pd.MultiIndex.from_frame(g[['pid','hour']])).to_numpy()
        assert np.isfinite(Y[y]).all()
        W[y]=d.drop_duplicates('t0').t0.dt.hour.value_counts(normalize=True).reindex([9,12,15]).values
        assert d.groupby('t0').pid.nunique().eq(g.pid.nunique()).all()
    groups=list(g.groupby(['h','hour']).indices.values())
    A=np.eye(len(g))
    for ix in groups:A[np.ix_(ix,ix)]-=1/len(ix)
    v=g.v11.values
    pp=P[P.site==site]
    ia=np.stack([np.flatnonzero(g.pid==a) for a in pp.a])
    ib=np.stack([np.flatnonzero(g.pid==b) for b in pp.b])
    assert np.array_equal(g.h.values[ia],g.h.values[ib])
    def contrast(z,y):return (z[ia]-z[ib])@W[y]
    def bound(x):
        x=x.copy()
        for idx in groups:
            if x[idx].min()>=0 and x[idx].max()<=1:continue
            lo,hi=-3,3
            for _ in range(50):
                mid=(lo+hi)/2
                if np.clip(x[idx]+mid,0,1).mean()<v[idx].mean():lo=mid
                else:hi=mid
            x[idx]=np.clip(x[idx]+mid,0,1)
        assert max(abs((x[i]-v[i]).mean()) for i in groups)<1e-10
        return x
    def fit(train):
        # Fit only within-band differences. Fixed explanatory layers have no camera labels.
        r=A@(np.mean([Y[y] for y in train],axis=0)-v)
        pool=pd.Series(r).groupby(g.pid).transform('mean').values
        pred={'v11':v,'shared':bound(v+.5*pool),'hourly':bound(v+.5*r)}
        for label,cols in [('terrain',['north','east','rel','steep']),('marine',['north','east','rel','steep','exposure','fetch_km','marine_ivt','in_layer'])]:
            B=A@g[cols].to_numpy()
            B/=np.maximum(1e-7,np.sqrt((B*B).mean(axis=0)))
            coef=np.linalg.solve(B.T@B+len(g)*np.eye(len(cols)),B.T@r)
            pred[label]=bound(v+B@coef)
        return pred
    def measure(z,y):
        d=contrast(z,y)
        truth=contrast(Y[y],y)
        hit=np.where(abs(truth)<1e-10,np.nan,np.where(abs(d)<1e-10,.5,d*truth>0))
        return np.array([100*abs(z-Y[y]).mean(),np.nanmean(hit),100*abs(d-truth).mean()]),d,truth,hit
    for test in years:
        train=[a for a in years if a!=test]
        candidates=fit(train)
        inner={y:fit([a for a in train if a!=y]) for y in train}
        perf={k:np.mean([measure(inner[y][k],y)[0] for y in train],axis=0) for k in candidates}
        b=perf['v11']
        eligible=[k for k,(e,r,d) in perf.items() if e<=b[0] and r>=b[1]]
        chosen=min(eligible,key=lambda k:perf[k][0]+perf[k][2])
        for k,(e,r,d) in perf.items():
            decisions.append([site,test,k,e,r,d,k==chosen])
        candidates['selected']=candidates[chosen]
        for label,z in candidates.items():
            (e,r,d),pred,truth,hit=measure(z,test)
            scores.append([site,test,test==max(years),label,chosen,len(pp),e,r,d,np.nansum(hit)])
            for a,b0,t,q,h in zip(pp.a,pp.b,truth,pred,hit):
                pairs.append([site,test,label,a,b0,t,q,h])
        rows.append(g[['site','pid','h','hour','v11']].assign(year=test,obs=Y[test],prediction=candidates[chosen],chosen=chosen))
S=pd.DataFrame(scores,columns=['site','year','latest','model','chosen','n','mae','rank','gap','correct'])
S.to_csv(out/'scores.csv',index=False)
pd.concat(rows).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(pairs,columns=['site','year','model','a','b','obs','pred','hit']).to_csv(out/'pairs.csv',index=False)
pd.DataFrame(decisions,columns=['site','test','candidate','inner_mae','inner_rank','inner_gap','selected']).to_csv(out/'selection.csv',index=False)
for title,t in [('all',S),('latest',S[S.latest])]:
    A=t.groupby(['site','model'])[['mae','rank','gap','correct','n']].mean().reset_index()
    A.to_csv(out/(title+'.csv'),index=False)
    print('RESULT',title,A.groupby('model').mean(numeric_only=True).round(5).to_string())
