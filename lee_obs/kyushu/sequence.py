"""Run in the pinned Kyushu working directory after rewet/water.py."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler



def windows(mask, length):
    """Counts overlapping complete windows by site without wrapping month ends."""
    total = np.vstack([np.zeros(mask.shape[1],int),mask.cumsum(axis=0)])
    return ((total[length:]-total[:-length])==length).sum(axis=0)


def fields():
    a = np.load('july.npz')
    w = pd.read_csv('sites.csv')
    v = a['vpd']
    l = np.load('rewet/lwc.npy')
    assert v.shape==l.shape==a['cf'].shape==(744,len(w))
    assert all(np.isfinite(z).all() for z in (l,v,a['cf']))
    wet = (l>=10)&(a['cf']>=.25)
    dry = v>=.5
    w['sub'] = a['sub'].mean(0)
    w['ambient'] = v.reshape(31,24,-1)[:,:9].mean((0,1))
    w['dry_hours'] = dry.sum(0)
    w['burden'] = np.maximum(v-.5,0).sum(0)
    w['onsets'] = (dry[1:-24]&~dry[:-25]&~wet[1:-24]).sum(0)
    w['wet_hours'] = wet.sum(0)
    w['runs'] = wet[0].astype(int)+(wet[1:]&~wet[:-1]).sum(0)
    w['six'] = windows(wet,6)
    w['gap24'] = windows(~wet,24)
    w['gap72'] = windows(~wet,72)
    w['gap168'] = windows(~wet,168)
    w['dry6'] = windows(dry,6)
    w['dry24'] = windows(dry,24)
    w['ever'] = (a['sub']>0).any(0).astype(float)
    return w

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

    if name=='upland_geo':
        east,north=b.x-130.5,b.y-32
        Z=np.c_[Z,east**2,north**2,east*north,east*b.z,north*b.z]
    if name.startswith('upland'):
        keep = b.z.to_numpy()>={'upland300':300,'upland750':750}.get(name,500)
        b,Z,y = b[keep],Z[keep],y[keep]
    G = (np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
    mainland = b.region.eq('Kyushu').to_numpy()
    env = q.merge(w,on=['x','y'],how='left',validate='many_to_one')
    assert env.onsets.notna().all()
    W = env.groupby('unit')[list(w.columns[2:])].mean().loc[b.index]
    assert W.notna().all().all()
    if name.endswith('strict'):
        take = (W.ever==0).to_numpy()
        W,Z,G,y,mainland = W[take],Z[take],G[take],y[take],mainland[take]
    W = W.drop(columns='ever')
    G[~mainland] = -1
    models = dict(base=0,background=5,hours=6,sequence=8,gaps=11,dry=13)
    extra = dict(proxy=[0],vpd=[1,2,3],proxy_vpd=[0,1,2,3],vpd_hours=[1,2,3,5],
                 vpd_gaps=[1,2,3,5,6,7,8,9,10])
    preds = {k:np.full(len(y),np.nan) for k in [*models,*extra]}
    for g in np.unique(G):
        test = G==g
        train = mainland & ~test
        B = np.c_[Z,W.to_numpy()]
        A = StandardScaler().fit(B[train]).transform(B)
        for k in preds:
            cols = extra[k] if k in extra else list(range(models[k]))
            M = A[:,list(range(Z.shape[1]))+[Z.shape[1]+i for i in cols]]
            fit = LogisticRegression(C=C,solver='newton-cholesky',tol=1e-7,max_iter=50).fit(M[train],y[train])
            preds[k][test] = fit.predict_proba(M[test])[:,1]
    for reg,idx in [('Kyushu',mainland),('Yakushima',~mainland)]:
        t,g = y[idx],G[idx]
        if len(np.unique(t))<2:
            assert reg=='Yakushima'
            continue
        loss,auc = {},{}
        for k,p in preds.items():
            assert np.isfinite(p).all()
            loss[k] = -np.log(np.where(t,p[idx],1-p[idx]))
            auc[k] = roc_auc_score(t,p[idx])

        pairs = list(zip(models,list(models)[1:]))+[('hours','gaps'),('hours','dry'),('base','dry')]
        pairs += [('base','proxy'),('base','vpd'),('proxy','proxy_vpd'),('vpd','vpd_hours'),
                  ('vpd_hours','vpd_gaps'),('vpd','vpd_gaps')]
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


if __name__ == '__main__':
    w=fields()
    d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
    rows=[]
    evaluate('upland',d,d,C=.1)
    evaluate('upland_wide',d,d,width=1.,C=.1)
    evaluate('upland_strict',d,d,C=.1)
    evaluate('upland_weak',d,d,C=1.)
    evaluate('wide',d,d,width=1.,C=.1)
    evaluate('pooled',d,d,C=.1)
    even=d.year%2==0
    major=d.datasetKey.str.startswith('848f7570')
    evaluate('even_odd',d[even],d[~even],C=.1)
    evaluate('odd_even',d[~even],d[even],C=.1)
    evaluate('source',d[major],d[~major],C=.1)
    for key in ['upland_geo','upland300','upland750']:
        evaluate(key,d,d,C=.1)
    evaluate('upland_even',d[even],d[~even],C=.1)
    evaluate('upland_odd',d[~even],d[even],C=.1)
    evaluate('upland_source',d[major],d[~major],C=.1)
    evaluate('weak',d,d,C=1)
    r=pd.DataFrame(rows,columns='scenario region n recorded blocks ref model auc0 auc1 loss0 loss1 gain_pct low high improved'.split())
    assert len(r.query("region=='Kyushu'"))==224 and not r.duplicated(['scenario','region','ref','model']).any()
    assert np.allclose(r.gain_pct,100*(1-r.loss1/r.loss0))
    r.to_csv(Path(__file__).with_name('results.csv'),index=False,float_format='%.8f')

