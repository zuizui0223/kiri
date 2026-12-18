from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import logit,expit
from scipy.optimize import minimize
from scipy.stats import rankdata,spearmanr
out=Path('liq_out')
d=pd.read_csv(out/'features.csv',dtype={'STATION':str})
def normalize(v):
 r=rankdata(v);return (r-r.mean())/r.std()
d['rankZ']=d.groupby('region').linear.transform(normalize)
d['liftNear']=d.below*np.arcsinh(d.rise/.01)
d['liquidShare']=d.liquid/(d.hit+.01)
d['logMean']=logit(d.groupby('region').equal.transform('mean'))
models={'common':[],'contact':['hit','near','under'],'water':['hit','near','under','liquid','liquidShare'],'physics':'hit near under liquid liquidShare depth position above liftNear inversion'.split()}
def fit(a,b,cols):
 def design(t):
  X=np.c_[np.ones(len(t)),t.logMean,t.rankZ]
  if not cols:return X
  v=t.groupby('region')[cols].transform('mean')
  return np.c_[X,((v-mu)/sd).clip(-2,2)]
 if cols:
  z=a.groupby('region')[cols].mean()
  mu=z.mean();sd=z.std(ddof=0).replace(0,1)
 X=design(a);y=a.matched.values
 prior=np.zeros(X.shape[1]);prior[1]=1
 # Shrink added predictors jointly given few training regions.
 lam=np.r_[np.full(3,.1),np.full(len(cols),len(cols)*.25)]
 def fun(v):
  r=v-prior;eta=X@v
  return (np.logaddexp(0,eta)-y*eta).sum()+.5*(lam*r)@r,X.T@(expit(eta)-y)+lam*r
 f=minimize(fun,prior,jac=True,bounds=[(None,None),(0,None),(.00001,None)]+[(None,None)]*len(cols),method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500})
 assert f.success
 return expit(design(b)@f.x)
p=[]
a=d[d.year==2023];v=d[d.year==2024]
for r,t in v.groupby('region'):
 for scheme,x in [('frozen',a),('other9',v[v.region!=r])]:
  assert not set(x.region)&set(t.region)
  b=t.copy();b['scheme']=scheme
  for k,cols in models.items():
   b[k]=fit(x,b,cols)
   assert np.array_equal(rankdata(b[k]),rankdata(b.linear))
  if scheme=='frozen':assert np.max(abs(b.common-t.common))<.0001
  p.append(b)
p=pd.concat(p,ignore_index=True)
p.to_csv(out/'predictions.csv',index=False)
rows=[]
for (scheme,panel,r),t in p.groupby(['scheme','panel','region']):
 y=t.matched.values
 for k in ['equal','ridge',*models]:
  x=t[k].values;e=(x-y)*100
  rows.append([scheme,panel,r,k,len(y),y.mean()*100,x.mean()*100,spearmanr(x,y).statistic if np.ptp(x) else np.nan,abs(e).mean(),abs(e-e.mean()).mean(),abs(e.mean()),np.sqrt(np.mean(e**2))])
m=pd.DataFrame(rows,columns='scheme panel region model n obs pred rho MAE localMAE levelMAE RMSE'.split())
m.to_csv(out/'regions.csv',index=False)
rng=np.random.default_rng(1218);rows=[]
for scheme,s in m.groupby('scheme'):
 for tag,t in [('all',s),('low',s[s.obs<1]),('new',s[s.panel=='new']),('prior',s[s.panel=='prior'])]:
  for k,g in t.groupby('model'):
   delta=g.MAE.values-t[t.model=='common'].MAE.values
   ci=np.quantile(rng.choice(delta,(10000,len(g))).mean(1),[.025,.975])
   rows.append([scheme,tag,k,len(g),g.n.sum(),g.rho.mean() if g.rho.notna().all() else np.nan,*g[['MAE','localMAE','levelMAE','RMSE']].mean(),delta.mean(),*ci,(delta<0).sum()])
s=pd.DataFrame(rows,columns='scheme subset model regions n rho MAE localMAE levelMAE RMSE delta lo hi wins'.split())
s.to_csv(out/'summary.csv',index=False)
print(s[s.subset=='all'].round(4))
