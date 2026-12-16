"""Compare nested models on identical supported cells within each scenario."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parent
MCI=['annual','contrast','season1','season2','season3']
CLIM=['temp','cold','rain','driest','vmean','vmax']

def climate(q):
    i=np.floor((34-q.y)*24).astype(int).clip(0,95)
    j=np.floor((q.x-129)*24).astype(int).clip(0,71)
    t,p,e=[np.load(k+'.npz')['values'][:,i,j] for k in ['tavg','prec','vapr']]
    v=np.maximum(0,.6108*np.exp(17.27*t/(t+237.3))-e)
    for k,a in zip(CLIM,[t.mean(0),t.min(0),p.sum(0),p.min(0),v.mean(0),v.max(0)]):
        q[k]=a
    return v

def evaluate(tag,q,labels,width=.5,alt=0,C=.1):
    surveyed=labels[(labels.target==0)&labels.species.notna()].unit
    q=q[q.unit.isin(surveyed)].copy()
    q['early']=q.year.le(2010)
    q['major']=q.datasetKey.str.startswith('848f7570')
    before=q.groupby('region').unit.nunique()
    q=q.dropna(subset=MCI+CLIM)
    agg=dict(region='first',z='mean',relief='mean',slope='mean',x='mean',y='mean',
             key='size',species='nunique',early='mean',major='mean',year='nunique',datasetKey='nunique')
    b=q.groupby('unit').agg({**agg,**dict.fromkeys(CLIM+MCI,'mean')})
    b=b[b.z>=alt]
    y=b.index.isin(labels[labels.target==1].unit).astype(int)
    main=b.region.eq('Kyushu').to_numpy()
    # Anchor spatial blocks at the centre of the 0.01-degree cell.
    lon=(b.index.to_numpy()//10000+.5)/100
    lat=(b.index.to_numpy()%10000+.5)/100
    G=np.floor(lon/width)*1000+np.floor(lat/width)
    G[~main]=-1
    z=np.c_[b.z,b.z**2,b.relief,b.slope,b.x,b.y,np.log1p(b[['key','species','year','datasetKey']]),b.early,b.major]
    if tag=='geo':
        x,r=b.x-130.5,b.y-32
        z=np.c_[z,x*x,x*r,r*r,x*b.z,r*b.z]
    B=np.c_[z,b[CLIM+MCI]]
    sets=dict(contrast=[0,1,2,3,4,5,7],base=[],climate=list(range(4)),vpd=list(range(6)),annual=list(range(7)),
              diel=list(range(8)),full=list(range(11)),no_vpd=[0,1,2,3,6,7,8,9,10])
    pred={k:np.full(len(b),np.nan) for k in sets}
    for g in np.unique(G):
        test=G==g
        train=main&~test
        A=StandardScaler().fit(B[train]).transform(B)
        for k,ix in sets.items():
            H=A[:,list(range(z.shape[1]))+[z.shape[1]+j for j in ix]]
            model=LogisticRegression(C=C,solver='newton-cholesky',tol=1e-8).fit(H[train],y[train])
            pred[k][test]=model.predict_proba(H[test])[:,1]
            if k=='contrast' and g!=-1:
                weights.append([tag,int(g),int(train.sum()),int(test.sum()),model.coef_[0,-1]])
    for reg,mask in [('Kyushu',main),('Yakushima',~main)]:
        t=y[mask]
        if len(np.unique(t))<2:continue
        losses={k:-np.log(np.where(t,p[mask],1-p[mask])) for k,p in pred.items()}
        for a,c in [('vpd','contrast'),('vpd','diel'),('base','climate'),('climate','vpd'),('vpd','annual'),('annual','diel'),
                    ('diel','full'),('vpd','full'),('climate','no_vpd')]:
            s=pd.DataFrame({'a':losses[a],'c':losses[c]}).groupby(G[mask]).sum().values
            def gain(x):return 100*(1-x[...,1]/x[...,0])
            lo=hi=np.nan
            if len(s)>1:
                samples=np.random.default_rng(716).choice(s,(4999,len(s)),axis=0).sum(1)
                lo,hi=np.quantile(gain(samples),[.025,.975])
            rows.append([tag,reg,before[reg],len(t),t.sum(),len(s),a,c,roc_auc_score(t,pred[a][mask]),
                         roc_auc_score(t,pred[c][mask]),losses[a].mean(),losses[c].mean(),
                         gain(s.sum(0)),lo,hi,(s[:,1]<s[:,0]).sum()])

if __name__=='__main__':
    rows=[]
    weights=[]
    q=pd.read_csv('sample_private.csv.gz')
    d=pd.read_csv('kyushu/points.csv.gz').query("region!='other' and quality!='coarse'")
    climate(q)
    for tag,kw in [('strict',{}),('upland',dict(alt=500)),('higher',dict(alt=750)),('high_wide',dict(alt=750,width=1)),('high_weak',dict(alt=750,C=1)),
                   ('wide',dict(width=1)),('geo',{}),('weak',dict(C=1))]:
        evaluate(tag,q,d,**kw)
    for i in [0,1]:
        evaluate(['even_odd','odd_even'][i],q[q.year%2==i],d[d.year%2!=i])
    evaluate('source',q[q.datasetKey.str.startswith('848f7570')],d[~d.datasetKey.str.startswith('848f7570')])
    evaluate('period',q[q.year.between(1991,2020)],d[d.year.between(1991,2020)])
    r=pd.DataFrame(rows,columns='scenario region before n positive blocks ref model auc0 auc1 loss0 loss1 gain low high improved'.split())
    assert np.allclose(r.gain,100*(1-r.loss1/r.loss0))
    r.to_csv(ROOT/'results.csv',index=False,float_format='%.8f')
    pd.DataFrame(weights,columns='scenario heldout train_n test_n contrast_log_odds_per_sd'.split()).to_csv(ROOT/'weights.csv',index=False)
