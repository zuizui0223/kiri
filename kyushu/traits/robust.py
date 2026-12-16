import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
rows=[]
for sp,month in [('Dryopteris maximowicziana','peak'),('family','peak')]:
 for variant in ['default','spline','major','coarse','fine','unique','old']:
  a=q[q.species!=sp].copy();t=d[~d.species.isin(['Vandenboschia quelpaertensis','Vandenboschia stenosiphon'])]
  if sp!='family':t=t[t.species==sp]
  else:t=t[t.target==1]
  if variant=='major':a=a[a.major];t=t[t.datasetKey.str.startswith('848f7570')]
  if variant=='old':a=a[a.year<=2010];t=t[t.year<=2010]
  if variant=='unique':a=a.drop_duplicates(['unit','x','y','species'])
  b=a.groupby('unit').agg(dict(species='nunique',key='size',**{k:'mean' for k in 'x y z major early tpi slope north east annual mpeak mmin vmax pmaxv pmin vminp'.split()}))
  y=b.index.isin(t.unit).astype(int)
  width={'coarse':1,'fine':.25}.get(variant,.5)
  G=(np.floor(b.x/width)*1000+np.floor(b.y/width)).to_numpy()
  M,V,P=(b.mpeak,b.vmax,b.pmaxv) if month=='peak' else (b.mmin,b.vminp,b.pmin)
  A=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(P),M,V]
  preds=np.zeros((len(y),3))
  for g in np.unique(G):
   tr=G!=g
   assert y[tr].sum()>0
   X=StandardScaler().fit(A[tr]).transform(A)
   m,h=X[:,-2:].T
   base=np.c_[X[:,:-2],h,h*h,X[:,2]*h,X[:,3]*h]
   if variant=='spline':
    z=X[:,2:3];u=SplineTransformer(n_knots=6,knots='quantile',include_bias=False).fit(z[tr]).transform(z)
    base=np.c_[base,u,u*h[:,None]]
   add=np.c_[base,m,m*m]
   for j,R in enumerate([base,add,np.c_[add,m*h]]):
    fit=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(R[tr],y[tr])
    preds[~tr,j]=fit.predict_proba(R[~tr])[:,1]
  loss=-np.log(np.where(y[:,None],preds,1-preds))
  sums=pd.DataFrame(loss).groupby(G).sum().values
  boot=np.random.default_rng(67).choice(sums,(4999,len(sums)),axis=0).sum(1)
  for j in [1,2]:
   gain=lambda s:100*(1-s[...,j]/s[...,0])
   lo,hi=np.quantile(gain(boot),[.025,.975])
   rows.append([sp,month,variant,j,len(y),y.sum(),len(sums),len(set(G[y==1])),roc_auc_score(y,preds[:,0]),roc_auc_score(y,preds[:,j]),gain(sums.sum(0)),lo,hi,gain(sums.sum(0)-sums).min()])
r=pd.DataFrame(rows,columns='taxon month variant stage n cases blocks occupied auc0 auc1 gain lo hi min_delete'.split())
r.to_csv('traits/robust.csv',index=False)
print(r.query("stage==2").round(3).to_string(index=False))
