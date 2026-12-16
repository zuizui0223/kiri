"""Separate changes from traits/screen.py using the same species."""
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
hab=pd.concat([pd.read_csv('traits/habitat.csv'),pd.read_csv('substrate/extra.csv')])
ids=d[d.species=='Hymenophyllum barbatum'].unit
restricted=q[~q.species.isin(hab.taxon)]
rows=[]
for tag,a in [('original',q),('same_cells',q[q.unit.isin(restricted.unit)]),('restricted',restricted)]:
 b=a.groupby('unit').agg(dict(species='nunique',key='size',**{k:'mean' for k in 'x y z major early tpi slope north east vmax pmaxv annual vavg pavg mpeak'.split()}))
 y=b.index.isin(ids).astype(int)
 G=np.floor(b.x.to_numpy()*2)*1000+np.floor(b.y.to_numpy()*2)
 month=pd.crosstab(a.unit,a.peakmonth,normalize='index').loc[b.index].values
 Z=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(b.pmaxv),b.vmax,b.vavg,np.log1p(b.pavg),month,b.annual,b.mpeak,b.mpeak-b.annual]
 P=np.zeros((len(b),8))
 for g in np.unique(G):
    tr=G!=g
    X=StandardScaler().fit(Z[tr]).transform(Z)
    h,m,p,w=X[:,13],X[:,-3],X[:,-2],X[:,-1]
    A=np.c_[X[:,:14],h*h,h*X[:,2],h*X[:,3]]
    B=np.c_[A,X[:,14:16]]
    C=np.c_[B,X[:,16:-3]]
    D=np.c_[C,m,m*m,m*h]
    for k,R in enumerate([A,B,C,D]):
        u=w if k==3 else p
        for j,T in enumerate([R,np.c_[R,u,u*u,u*h]]):
            P[~tr,2*k+j]=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(T[tr],y[tr]).predict_proba(T[~tr])[:,1]
 L=-np.log(np.where(y[:,None],P,1-P)).mean(0)
 for k,model in enumerate(['previous','annual_climate','month_fraction','annual_MCI_deviation']):
    rows.append([tag,model,len(b),sum(y),L[2*k],L[2*k+1],100*(1-L[2*k+1]/L[2*k])])
r=pd.DataFrame(rows,columns='background model n cases base_loss added_loss gain_pct'.split())
assert abs(r.iloc[0].gain_pct+.8657264)<.001 and abs(r.iloc[-1].gain_pct-3.36168762)<.001
r.to_csv('substrate/audit.csv',index=False)
print(r.round(4).to_string(index=False))
