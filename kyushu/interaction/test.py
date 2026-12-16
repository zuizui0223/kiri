"""Run in kyushu/ after extract.py and field.py."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
s=pd.read_csv('sites.csv')
a=np.load('july.npz')
v=a['vpd'].reshape(31,24,-1)[:,:9].reshape(279,-1)
s['p90']=np.quantile(v,.9,axis=0)
s['avg']=v.mean(0)
s['sub']=a['sub'].mean(0)
q=d[(d.target==0)&d.species.notna()&d.annual.notna()].merge(s,on=['x','y'],validate='many_to_one')
assert not q.family.eq('Hymenophyllaceae').any()
q['major']=q.datasetKey.str.startswith('848f7570')
q['early']=q.year.le(2010)
b=q.groupby('unit').agg(dict(region='first',x='mean',y='mean',z='mean',species='nunique',key='size',
    major='mean',early='mean',sub='mean',annual='mean',july='mean',avg='mean',p90='mean'))
t=d[(d.target==1)&d.unit.isin(b.index)]
main=b.region.eq('Kyushu').to_numpy()
groups=(np.floor(b.x*2)*1000+np.floor(b.y*2)).to_numpy()
groups[~main]=-1
assert (main.sum(),(~main).sum())==(905,39)
names=t[t.region=='Kyushu'].groupby('species').unit.nunique().sort_values(ascending=False)
targets=['family']+names[names>=20].index.tolist()
Z=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b['sub']]
out=[]
for scenario,mci,vpd,C in [('primary','annual','p90',.1),('monthly','july','p90',.1),
                           ('mean','annual','avg',.1),('weaker','annual','p90',1),('altitude','annual','p90',.1)]:
    A=np.c_[Z,b[mci],b[vpd]]
    assert np.isfinite(A).all()
    for name in targets:
        y=b.index.isin(t.unit if name=='family' else t[t.species==name].unit).astype(int)
        P=np.full((len(b),3),np.nan)
        co=[]
        for g in np.unique(groups):
            test=groups==g
            train=main&~test
            X=StandardScaler().fit(A[train]).transform(A)
            m,h=X[:,-2:].T
            base=np.c_[X[:,:-2],h,h*h]
            if scenario=='altitude': base=np.c_[base,X[:,2]*h,X[:,3]*h]
            add=np.c_[base,m,m*m]
            for j,R in enumerate((base,add,np.c_[add,m*h])):
                fit=LogisticRegression(C=C,solver='newton-cholesky',tol=1e-8).fit(R[train],y[train])
                P[test,j]=fit.predict_proba(R[test])[:,1]
            if g==-1: beta=fit.coef_[0,-1]
            else: co.append(fit.coef_[0,-1])
        assert np.isfinite(P).all()
        for region,idx in [('Kyushu',main),('Yakushima',~main)]:
            p,u,G=P[idx],y[idx],groups[idx]
            loss=-np.log(np.where(u[:,None],p,1-p))
            auc=[roc_auc_score(u,k) if len(set(u))==2 else np.nan for k in p.T]
            sums=pd.DataFrame(loss).groupby(G).sum().values
            gain=lambda x,i,j: 100*(1-x[...,j]/x[...,i])
            lo=hi=np.nan
            if region=='Kyushu':
                boot=np.random.default_rng(451).choice(sums,(4999,len(sums)),axis=0).sum(1)
                lo,hi=np.quantile(gain(boot,1,2),[.025,.975])
            out.append([scenario,region,name,len(u),u.sum(),len(sums),len(set(G[u==1])),
                        *auc,*loss.mean(0),gain(loss.mean(0),0,1),gain(loss.mean(0),1,2),
                        gain(loss.mean(0),0,2),lo,hi,beta,sum(np.array(co)>0),sum(sums[:,2]<sums[:,1])])
r=pd.DataFrame(out,columns='scenario region taxon n cases blocks positive_blocks auc_base auc_add auc_int loss_base loss_add loss_int add_pct int_pct total_pct lo hi beta_main positive_fits improved_blocks'.split())
assert len(r)==80 and not r.duplicated(['scenario','region','taxon']).any()
assert np.allclose(r.int_pct,100*(1-r.loss_int/r.loss_add))
r.to_csv('interaction/results.csv',index=False,float_format='%.8f')
print(r.query("scenario=='primary'")[['region','taxon','cases','positive_blocks','auc_add','auc_int','int_pct','lo','hi','beta_main','positive_fits']].round(3).to_string(index=False))
print(r.query("region=='Kyushu'").pivot(index='taxon',columns='scenario',values='int_pct').round(3))
x=b[main].copy()
x['family']=x.index.isin(t.unit)
x['vq']=x.index.isin(t[t.species=='Vandenboschia quelpaertensis'].unit)
x['block']=groups[main]
print(x[['annual','p90','z']].corr(method='spearman'))
for col in ['annual','p90']:
    x[col+'_q']=pd.qcut(x[col],4,labels=[1,2,3,4])
u=x.groupby(['annual_q','p90_q'],observed=False).agg(n=('family','size'),family=('family','sum'),vq=('vq','sum'),blocks=('block','nunique'))
assert u.n.sum()==905 and u.family.sum()==203
u.to_csv('interaction/support.csv')
print(u)
