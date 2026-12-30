"""Mountain-specific May–October calibration with nested year exclusion."""
from pathlib import Path
import numpy as np
import pandas as pd
out=Path('cluster29')
out.mkdir(exist_ok=True)
X=pd.read_csv('docs/kyumarine27/predictions.csv')
P=pd.read_csv('docs/kyumarine27/pairs.csv')
terrain=pd.read_csv('docs/kyushu02/patch.csv')
X=X.merge(terrain[['cam','pid','hour','unit','north','east','steep','rel']],on=['cam','pid','hour'],validate='1:1')
M=pd.read_pickle(next(Path('r14').rglob('ten.pkl')))
M=M[M.t0.dt.month.between(5,10)&M.t0.dt.hour.isin([9,12,15])]
M=M.assign(hour=M.t0.dt.hour)
assert len(X)==330 and len(P)==31
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
wind=pd.read_csv('docs/kyuwind23/predictions.csv')
X=X.merge(wind[['cam','pid','hour','lift','barrier','valley']],on=['cam','pid','hour'],validate='1:1')
scores=[]; rows=[]; pairs=[]; clusters=[]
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

    features=['north','east','rel','lift','barrier','valley']
    F=g.groupby('pid')[features].mean()
    B=StandardScaler().fit_transform(F)
    H=HDBSCAN(min_cluster_size=4,min_samples=3).fit(B)
    ids=F.index.get_indexer(g.pid)
    unit=g.unit.to_numpy()
    assert (ids>=0).all()
    clusters.append(F.assign(site=site,cluster=H.labels_,strength=H.probabilities_).reset_index())
    D=cdist(B,B)
    for test in years:
        train=[a for a in years if a!=test]
        r=np.mean([Y[y] for y in train],axis=0)-v
        local=bound(v+.5*pd.Series(A@r).groupby(g.pid).transform('mean').to_numpy())
        cache={}
        def predict(excluded):
            excluded=tuple(sorted(excluded))
            if excluded in cache:return cache[excluded]
            keep=~np.isin(unit,excluded)
            # Reference levels computed strictly among retained units.
            adj=np.full(len(v),np.nan)
            for ix in groups:
                i=ix[keep[ix]]
                if len(i)>=2:adj[i]=r[i]-r[i].mean()
            vals=pd.Series(adj).groupby(g.pid).mean().reindex(F.index).values
            good=np.flatnonzero(np.isfinite(vals))
            effect=np.zeros((2,len(F)))
            for j,h in enumerate(H.labels_):
                pool=good[H.labels_[good]==h]
                if h>=0 and len(pool):
                    effect[0,j]=vals[pool].mean()
                if len(good):
                    effect[1,j]=vals[good[np.argsort(D[j,good])[:3]]].mean()
            pred={'v11':v}
            for name,delta in zip(['hdb','knn'],effect):
                x=delta[ids]
                if name=='hdb':
                    for ix in groups:
                        i=ix[H.labels_[ids[ix]]>=0]
                        if len(i):x[i]-=x[i].mean()
                else:x=A@x
                pred[name]=bound(v+.5*x)
            if not excluded:pred['local50']=local
            cache[excluded]=pred
            return pred
        for mode in ['year','year_unit']:
            hide=mode=='year_unit'
            models=list(predict(set()))[:3 if hide else 4]
            for label in models:
                z=np.empty(len(v))
                for u in np.unique(unit):
                    take=unit==u
                    z[take]=predict({u} if hide else set())[label][take]
                for i in range(len(v)):
                    rows.append([site,test,mode,label,g.pid.iloc[i],g.hour.iloc[i],g.h.iloc[i],Y[test][i],z[i]])
                truth=contrast(Y[test],test)
                hits=[]; gaps=[]
                for i,(a,b0) in enumerate(zip(ia,ib)):
                    omit={unit[a[0]],unit[b0[0]]} if hide else set()
                    q=predict(omit)[label]
                    diff=(q[a]-q[b0])@W[test]
                    hit=np.nan if abs(truth[i])<1e-10 else .5 if abs(diff)<1e-10 else float(diff*truth[i]>0)
                    hits.append(hit);gaps.append(abs(diff-truth[i]))
                    pairs.append([site,test,mode,label,g.pid.iloc[a[0]],g.pid.iloc[b0[0]],truth[i],diff,hit])
                scores.append([site,test,test==max(years),mode,label,100*abs(z-Y[test]).mean(),np.nanmean(hits),100*np.mean(gaps),np.nansum(hits),np.isfinite(hits).sum()])
S=pd.DataFrame(scores,columns=['site','year','latest','mode','model','mae','rank','gap','hits','n'])
S.to_csv(out/'scores.csv',index=False)
pd.concat(clusters).to_csv(out/'clusters.csv',index=False)
pd.DataFrame(rows,columns=['site','year','mode','model','pid','hour','h','obs','pred']).to_csv(out/'predictions.csv',index=False)
pd.DataFrame(pairs,columns=['site','year','mode','model','a','b','obs','pred','hit']).to_csv(out/'pairs.csv',index=False)
for title,t in [('all',S),('latest',S[S.latest])]:
    a=t.groupby(['site','mode','model'])[['mae','rank','gap']].mean().reset_index()
    a.to_csv(out/(title+'.csv'),index=False)
    print(title,a.groupby(['mode','model']).mean(numeric_only=True).to_string())
