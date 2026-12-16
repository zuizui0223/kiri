import pandas as pd,numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
q=pd.read_csv('season/env.csv.gz').query("region=='Kyushu'")
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'")
b=q.groupby('unit').agg(dict(species='nunique',key='size',**{k:'mean' for k in 'x y z major early tpi slope north east annual mpeak vmax pmaxv'.split()}))
t=d[(d.species=='Vandenboschia quelpaertensis')&d.unit.isin(b.index)]
y=b.index.isin(t.unit).astype(int)
print(t.year.min(),t.year.max(),t.coordinateUncertaintyInMeters.notna().sum())
G=(np.floor(b.x*2)*1000+np.floor(b.y*2)).to_numpy()
mth=pd.crosstab(q.unit,q.peakmonth,normalize='index').loc[b.index].values
A=np.c_[b.x,b.y,b.z,b.z**2,np.log1p(b.species),np.log1p(b.key),b.major,b.early,b.tpi,b.slope,b.north,b.east,np.log1p(b.pmaxv),b.annual,b.mpeak,b.vmax]
out=[]
for model in ['default','month','annual_month','flexible']:
 P=np.zeros((len(b),2));slopes=np.zeros(len(b))
 for g in np.unique(G):
  tr=G!=g
  X=StandardScaler().fit(A[tr]).transform(A)
  w,m,h=X[:,-3:].T
  base=np.c_[X[:,:-3],h,h*h,X[:,2]*h,X[:,3]*h]
  if model!='default':base=np.c_[base,mth]
  if model in ['annual_month','flexible']:base=np.c_[base,w,w*w,w*h]
  if model=='flexible':base=np.c_[base,X[:,0]*X[:,1],X[:,0]**2,X[:,1]**2,X[:,2]**3,h[:,None]*mth]
  for j,R in enumerate([base,np.c_[base,m,m*m,m*h]]):
   f=LogisticRegression(C=.1,solver='newton-cholesky',tol=1e-8).fit(R[tr],y[tr])
   P[~tr,j]=f.predict_proba(R[~tr])[:,1]
  u,v,k=f.coef_[0,-3:]
  slopes[~tr]=(u+2*v*m+k*h)[~tr]
 loss=-np.log(np.where(y[:,None],P,1-P)).mean(0)
 out.append([model,100*(1-loss[1]/loss[0]),*[roc_auc_score(y,p) for p in P.T],(slopes>0).mean(),(slopes[y==1]>0).sum(),np.median(slopes),np.median(slopes[y==1])])
b['target']=y
b['bin']=pd.qcut(b.mpeak,4,labels=[1,2,3,4])
s=b.groupby('bin',observed=True).agg(n=('target','size'),cases=('target','sum'),mean_z=('z','mean'),mean_vpd=('vmax','mean'))
print(s);s.to_csv('season/support.csv')
r=pd.DataFrame(out,columns='scenario gain auc0 auc1 fraction_positive cases_positive median_slope case_median'.split());print(r.to_string(index=False));r.to_csv('season/direction.csv',index=False)
