"""Kyushu mainland. Features exclude every family whose record is tested."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from fit import ROOT, CLIM, climate

FOCAL='Hymenophyllaceae'
OTHER=['Aspleniaceae','Dryopteridaceae','Polypodiaceae']
DAY=[f'day_{i:02}' for i in range(1,13)]
NIGHT=[f'night_{i:02}' for i in range(1,13)]
FEATURES=['annual','day','night','contrast','mean_dn','dry_day','dry_night','dry_diff']+DAY+NIGHT


def prepare():
    q=pd.read_csv('families_private.csv.gz').query("region=='Kyushu'").copy()
    labels=pd.read_csv('kyushu/points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
    v=climate(q)
    idx=np.argsort(-v.T,axis=1,kind='stable')[:,:3]
    for k,cols in [('dry_day',DAY),('dry_night',NIGHT)]:
        q[k]=np.take_along_axis(q[cols].to_numpy(),idx,axis=1).mean(1)
    q['dry_diff']=q.dry_day-q.dry_night
    q['mean_dn']=(q.day+q.night)/2
    q['early']=q.year.le(2010)
    q['major']=q.datasetKey.str.startswith('848f7570')
    return q.dropna(subset=CLIM+FEATURES),labels


def cells(q,exclude,alt):
    use=q[~q.family.isin(exclude)]
    assert not set(use.family).intersection(exclude)
    agg=dict(z='mean',relief='mean',slope='mean',x='mean',y='mean',key='size',
             species='nunique',early='mean',major='mean',year='nunique',datasetKey='nunique')
    b=use.groupby('unit').agg({**agg,**dict.fromkeys(CLIM+FEATURES,'mean')})
    return b[b.z>=alt]


def evaluate(b,labels,family,scenario,alt,width=.5,paired=None):
    y=b.index.isin(labels[labels.family==family].unit).astype(int)
    ix=b.index.to_numpy()
    g=np.floor((ix//10000+.5)/(100*width))*1000+np.floor((ix%10000+.5)/(100*width))
    z=np.c_[b.z,b.z**2,b.relief,b.slope,b.x,b.y,np.log1p(b[['key','species','year','datasetKey']]),b.early,b.major,b[CLIM]]
    sets={'base':[],'contrast':['contrast']}
    if scenario=='single':
        sets.update({k:[k] for k in FEATURES[:8]})
        sets.update(joint=['day','night'],allocation=['mean_dn','contrast'],months_day=DAY,months_night=NIGHT)
    x=np.c_[z,b[FEATURES]]
    pred={k:np.full(len(y),np.nan) for k in sets}
    weights={k:[] for k in sets}
    for block in np.unique(g):
        test=g==block
        tr=~test
        a=StandardScaler().fit(x[tr]).transform(x)
        for k,cols in sets.items():
            h=a[:,list(range(z.shape[1]))+[z.shape[1]+FEATURES.index(c) for c in cols]]
            fit=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(h[tr],y[tr])
            pred[k][test]=fit.predict_proba(h[test])[:,1]
            weights[k].append(fit.coef_[0,z.shape[1]:])
    loss={k:-np.log(np.where(y,p,1-p)) for k,p in pred.items()}
    rows=[]
    comparisons=[('base',k) for k in sets if k!='base']
    if scenario=='single':
        comparisons+=[('mean_dn','allocation'),('day','joint'),('night','joint'),('night','day')]
    for ref,k in comparisons:
        s=pd.DataFrame({'a':loss[ref],'b':loss[k]}).groupby(g).sum().values
        if paired is not None:
            paired.append(s)
        boot=np.random.default_rng(716).choice(s,(4999,len(s)),axis=0).sum(1)
        lo,hi=np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975])
        w=np.array(weights[k])
        rows.append(dict(scenario=scenario,alt=alt,family=family,n=len(y),recorded=y.sum(),
                         blocks=len(s),ref=ref,model=k,auc0=roc_auc_score(y,pred[ref]),
                         auc1=roc_auc_score(y,pred[k]),gain=100*(1-loss[k].mean()/loss[ref].mean()),
                         low=lo,high=hi,improved=(s[:,1]<s[:,0]).sum(),
                         coef1=np.median(w[:,0]) if w.shape[1]<=2 else np.nan,
                         coef2=np.median(w[:,1]) if w.shape[1]==2 else np.nan,
                         positive1=(w[:,0]>0).sum() if w.shape[1]<=2 else np.nan))
    return rows


if __name__=='__main__':
    q,labels=prepare()
    rows=[]
    for alt in [0,500,750]:
        for f in [FOCAL]+OTHER:
            b=cells(q,[f],alt)
            rows.extend(evaluate(b,labels,f,'single',alt))
    differences=[]
    for other in OTHER:
        paired=[]
        b=cells(q,[FOCAL,other],750)
        for f in [FOCAL,other]:
            rows.extend(evaluate(b,labels,f,'shared_'+other,750,paired=paired))
        s=np.column_stack(paired)
        def delta(x):
            return 100*(x[...,3]/x[...,2]-x[...,1]/x[...,0])
        boot=np.random.default_rng(716).choice(s,(4999,len(s)),axis=0).sum(1)
        omit=delta(s.sum(0)-s)
        differences.append([other,len(b),len(s),delta(s.sum(0)),*np.quantile(delta(boot),[.025,.975]),
                            omit.min(),omit.max()])
    pd.DataFrame(differences,columns='other cells blocks gain_difference low high omit_min omit_max'.split()).to_csv(
        ROOT/'diel_difference.csv',index=False,float_format='%.7f')
    out=pd.DataFrame(rows)
    old=pd.read_csv(ROOT/'results.csv')
    for alt,tag in [(0,'strict'),(500,'upland'),(750,'higher')]:
        a=old.query("region=='Kyushu' and scenario==@tag and ref=='vpd' and model=='contrast'").iloc[0]
        b=out.query("scenario=='single' and family==@FOCAL and alt==@alt and model=='contrast'").iloc[0]
        assert np.allclose([a.n,a.auc1,a.gain],[b.n,b.auc1,b.gain])
    out.to_csv(ROOT/'diel.csv',index=False,float_format='%.7f')
