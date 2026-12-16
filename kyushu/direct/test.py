"""Run from kyushu/ after community/land.py."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

d = pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
rows = []

def evaluate(name, features, labels, width=.5, C=1):
    q = features[(features.target==0)&features.species.notna()].copy()
    assert not q.family.eq('Hymenophyllaceae').any()
    q['early'] = q.year.le(2010)
    q['major'] = q.datasetKey.str.startswith('848f7570')
    b = q.groupby('unit').agg(dict(region='first',z='mean',x='mean',y='mean',
        key='size',species='nunique',early='mean',major='mean',year='nunique',datasetKey='nunique'))
    if features is not labels:
        surveyed = labels[(labels.target==0)&labels.species.notna()].unit
        b = b[b.index.isin(surveyed)]
    y = b.index.isin(labels[labels.target==1].unit).astype(int)
    Z = np.c_[b.z,b.z**2,b.x,b.y,np.log1p(b[['key','species','year','datasetKey']]),b.early,b.major]
    F,X = [pd.crosstab(q.unit,q[k]).loc[b.index].gt(0).to_numpy(float) for k in ('family','species')]
    G = (np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    mainland = b.region.eq('Kyushu').to_numpy()
    G[~mainland] = -1
    P = np.zeros((len(y),3))
    for g in np.unique(G):
        test = G==g
        train = mainland & ~test
        A = StandardScaler().fit(Z[train]).transform(Z)
        for j,M in enumerate((A,np.c_[A,F],np.c_[A,F,X])):
            model = LogisticRegression(C=C,max_iter=1000,tol=1e-7).fit(M[train],y[train])
            P[test,j] = model.predict_proba(M[test])[:,1]
    assert np.all((P>0)&(P<1))
    for reg,idx in [('Kyushu',mainland),('Yakushima',~mainland)]:
        t,p,g = y[idx],P[idx],G[idx]
        if len(np.unique(t))<2: continue
        loss = -np.log(np.where(t[:,None],p,1-p))
        sums = pd.DataFrame(loss).groupby(g).sum().values
        gain = lambda a: 100*(1-a[...,2]/a[...,0])
        lo=hi=np.nan
        if len(sums)>1:
            boot = np.random.default_rng(716).choice(sums,(4999,len(sums)),axis=0).sum(axis=1)
            lo,hi = np.quantile(gain(boot),[.025,.975])
        rows.append([name,reg,len(t),sum(t),len(sums),*(roc_auc_score(t,u) for u in p.T),
                     *loss.mean(0),gain(loss.mean(0)),lo,hi,(sums[:,2]<sums[:,0]).sum()])

evaluate('primary',d,d)
evaluate('small_blocks',d,d,.2)
evaluate('strong_penalty',d,d,C=.1)
major=d.datasetKey.str.startswith('848f7570')
for name,q in [('major',d[major]),('others',d[~major])]:
    evaluate(name,q,q)
evaluate('major_to_others',d[major],d[~major])
even=d.year%2==0
evaluate('even_to_odd',d[even],d[~even])
evaluate('odd_to_even',d[~even],d[even])
evaluate('strong_source',d[major],d[~major],C=.1)
evaluate('strong_even',d[even],d[~even],C=.1)
evaluate('strong_odd',d[~even],d[even],C=.1)
r=pd.DataFrame(rows,columns='scenario region n recorded blocks auc_base auc_family auc_species loss_base loss_family loss_species gain_pct low high improved_blocks'.split())
assert r.iloc[:2].n.tolist()==[3875,92] and r.iloc[:2].recorded.tolist()==[582,46]
r.to_csv('direct/results.csv',index=False,float_format='%.8f')
print(r.round(3).to_string(index=False))
