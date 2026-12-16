import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
obs=pd.read_csv('records.csv')
cell=pd.read_csv('cell.csv')
known=set(obs[obs.cohort=='old'].unit)
o=obs[(obs.cohort=='new')&~obs.unit.isin(known)]
base=o.groupby('unit').agg(dict(target='max',key='size',block='first',**{k:'mean' for k in ['z','z2','share','source','x','y']}))
rows=[]
for cut in [0,.01,.05]:
 c=cell[(cell.cut==cut)&(cell.minctrl==1)]
 b=base.join(o.merge(c,on='cell').groupby('unit')[['relief','cf_h','estimated']].mean(),how='inner')
 y=b.target.values
 for ctrl in [[],['z','z2','share','source','cf_h','estimated'],['z','z2','share','source','cf_h','estimated','x','y','key']]:
  # Test a positive relief association in held-out grid cells, permuting within block.
  features=ctrl+['relief']
  X=StandardScaler().fit_transform(b[features])
  beta=LogisticRegression(C=1,tol=1e-9).fit(X,y).coef_[0,-1]
  if ctrl:
   p=LogisticRegression(C=1,tol=1e-9).fit(X[:,:-1],y).predict_proba(X[:,:-1])[:,1]
  else:p=np.full(len(y),y.mean())
  r=y-p
  x=X[:,-1];rng=np.random.default_rng(2026)
  sim=np.zeros(19999);mixed=0;contrib=[]
  for idx in b.groupby('block').indices.values():
   if len(set(y[idx]))==2:mixed+=1
   centered=x[idx]-x[idx].mean()
   sim+=rng.permuted(np.broadcast_to(centered,(len(sim),len(idx))),axis=1)@r[idx]
   contrib.append(centered@r[idx])
  stat=sum(contrib)
  rows.append([cut,len(ctrl),len(y),sum(y),mixed,b.relief[y==1].mean(),b.relief[y==0].mean(),beta,stat,(1+(sim>=stat-1e-12).sum())/20000])
t=pd.DataFrame(rows,columns='cut covariates n cases mixed_blocks recorded other beta score p_positive'.split())
print(t.round(5).to_string(index=False));t.to_csv('association.csv',index=False)
