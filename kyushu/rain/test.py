"""Run from kyushu/ after rain/features.py. See README.md."""
from scipy.sparse import csr_matrix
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
    w = pd.read_csv('rain/local_'+(name if name in ['trace','day','nearest','dense'] else 'main')+'.csv')
    cols = ['sub','ambient','dry_hours','burden','onsets','dry_peak','rain_mm','rain_hours','rain_gap','free_hours','wet_hours','cloud_dose','hit','dose','gain','excess']
    env = q.merge(w[['x','y','region']+cols],on=['x','y','region'],how='left',validate='many_to_one')
    assert env.onsets.notna().all()
    W = env.groupby('unit')[cols].mean().loc[b.index]
    ok = W.notna().all(axis=1).to_numpy()
    W,Z,F,X,y,G,mainland = [m[ok] for m in (W.to_numpy(),Z,F,X,y,G,mainland)]
    G[~mainland] = -1
    models = dict(rain=10,cloud=12,gaps=16)
    preds = {}
    for k in models:
        for plus in ([False,True] if name=='pooled' else [False]):
            preds[k+('_flora' if plus else '')] = np.full(len(y),np.nan)
    for g in np.unique(G):
        test = G==g
        train = mainland & ~test
        B = np.c_[Z,W]
        A = StandardScaler().fit(B[train]).transform(B)
        for k,n in models.items():
            H = A[:,:Z.shape[1]+n]
            for key,M in [(k,H),(k+'_flora',np.c_[H,F,X])]:
                if key not in preds:continue
                M = csr_matrix(M)
                fit = LogisticRegression(C=C,solver='newton-cholesky',tol=1e-7,max_iter=50).fit(M[train],y[train])
                preds[key][test] = fit.predict_proba(M[test])[:,1]
    for reg,idx in [('Kyushu',mainland),('Yakushima',~mainland)]:
        t,g = y[idx],G[idx]
        assert len(np.unique(t))==2
        loss,auc = {},{}
        for k,p in preds.items():
            assert np.isfinite(p).all()
            loss[k] = -np.log(np.where(t,p[idx],1-p[idx]))
            auc[k] = roc_auc_score(t,p[idx])
        pairs = [(i+sf,j+sf) for sf in ('','_flora') for i,j in [('rain','cloud'),('cloud','gaps'),('rain','gaps')] if i+sf in preds]
        for i,j in pairs:
            s = pd.DataFrame({'i':loss[i],'j':loss[j]}).groupby(g).sum().values
            gain = lambda a: 100*(1-a[...,1]/a[...,0])
            lo=hi=np.nan
            if len(s)>1:
                boot=np.random.default_rng(716).choice(s,(4999,len(s)),axis=0).sum(axis=1)
                lo,hi=np.quantile(gain(boot),[.025,.975])
            rows.append([name,reg,len(t),sum(t),len(s),i,j,auc[i],auc[j],loss[i].mean(),loss[j].mean(),
                         gain(s.sum(0)),lo,hi,(s[:,1]<s[:,0]).sum()])
    print(name,len(y),flush=True)

evaluate('pooled',d,d,C=.1)
even=d.year%2==0
major=d.datasetKey.str.startswith('848f7570')
evaluate('even_odd',d[even],d[~even],C=.1)
evaluate('odd_even',d[~even],d[even],C=.1)
evaluate('source',d[major],d[~major],C=.1)
evaluate('weak',d,d,C=1)
for name in ['trace','day','nearest','dense']:
    evaluate(name,d,d,C=.1)
w=pd.read_csv('rain/local_main.csv')
ds=d.merge(w.loc[w.strict,['x','y']],on=['x','y'])
evaluate('strict',ds,ds,C=.1)
r=pd.DataFrame(rows,columns='scenario region n recorded blocks ref model auc0 auc1 loss0 loss1 gain_pct low high improved'.split())
assert len(r)==66 and not r.duplicated(['scenario','region','ref','model']).any()
assert np.allclose(r.gain_pct,100*(1-r.loss1/r.loss0))
r.to_csv('rain/results.csv',index=False,float_format='%.8f')
