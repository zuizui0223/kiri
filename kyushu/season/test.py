"""Run from kyushu/ after season/climate.py."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
q=pd.read_csv('season/env.csv.gz')
assert not q.target.any()
b=q.groupby('unit').agg(dict(region='first',species='nunique',key='size',**{k:'mean' for k in 'x y z major early tpi slope north east annual mpeak mmin vmax pmaxv pmin vminp vavg pavg extreme stress msummer summer psummer'.split()}))
t=d[(d.target==1)&d.unit.isin(b.index)]
main=b.region.eq('Kyushu').to_numpy()
groups=(np.floor(b.x*2)*1000+np.floor(b.y*2)).to_numpy()
groups[~main]=-1
print(main.sum(),(~main).sum())
names=t[t.region=='Kyushu'].groupby('species').unit.nunique().sort_values(ascending=False)
targets=['family']+names[names>=20].index.tolist()
Z=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east]
out=[]
for scenario,mci,vpd,rain in [('peak','mpeak','vmax','pmaxv'),('annual','annual','vavg','pavg'),('peak_annual','annual','vmax','pmaxv'),('extreme','mpeak','extreme','pmaxv'),('dryyear','annual','stress','pavg'),('lowrain','mmin','vminp','pmin'),('summer','msummer','summer','psummer'),('simple','mpeak','vmax','pmaxv'),('weak','mpeak','vmax','pmaxv')]:
    A=np.c_[Z,np.log1p(b[rain]),b[mci],b[vpd]]
    C=1 if scenario=='weak' else .1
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
            if scenario!='simple': base=np.c_[base,X[:,2]*h,X[:,3]*h]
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
assert len(r)==18*len(targets) and not r.duplicated(['scenario','region','taxon']).any()
assert np.allclose(r.int_pct,100*(1-r.loss_int/r.loss_add))
r.to_csv('season/results.csv',index=False,float_format='%.8f')
print(r.query("scenario=='peak'")[['region','taxon','cases','positive_blocks','auc_add','auc_int','int_pct','lo','hi','beta_main','positive_fits']].round(3).to_string(index=False))
print(r.query("region=='Kyushu'").pivot(index='taxon',columns='scenario',values='int_pct').round(3))
