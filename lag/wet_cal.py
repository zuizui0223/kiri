from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.stats import rankdata,spearmanr
from scipy.optimize import minimize
out=Path('ext_out')
o=pd.read_csv('lag/split_crossfit.csv',dtype={'STATION':str})
b=pd.read_csv(out/'panel.csv',dtype={'STATION':str})
assert len(o)==47 and o.year.eq(2023).all() and b.year.eq(2024).all()
assert b.STATION.is_unique and not set(b.STATION)&set(o.STATION)
def avg(t,k):return t.groupby('region')[k].transform('mean').values
def norm(x):
 z=rankdata(x);return (z-z.mean())/z.std()
lo,hi=avg(o,'rh').min(),avg(o,'rh').max()
def design(t,kind):
 z=t.groupby('region').linear.transform(norm).values
 h=np.clip((avg(t,'rh')-lo)/(hi-lo),0,1)
 X=np.c_[np.ones(len(z)),logit(avg(t,'equal')),z]
 if kind!='common':X=np.c_[X,h-.5]
 if kind=='humidity':X=np.c_[X,z*(h-.5)]
 return X
params=[]
for kind in ['common','shift','humidity']:
 X=design(o,kind);y=o.matched.values
 prior=np.zeros(X.shape[1]);prior[1]=1
 def loss(v):
  u=X@v;d=v-prior
  return (np.logaddexp(0,u)-y*u).sum()+.05*d@d,X.T@(expit(u)-y)+.1*d
 constraints=[] if kind!='humidity' else [{'type':'ineq','fun':lambda v:v[2]-abs(v[4])/2-1e-5}]
 fit=minimize(loss,prior,jac=True,method='SLSQP',constraints=constraints,bounds=[(None,None),(0,None),(1e-5,None)]+[(None,None)]*(len(prior)-3),options={'ftol':1e-12})
 assert fit.success
 params.append([kind,lo,hi,*fit.x])
 b[kind]=expit(design(b,kind)@fit.x)
pd.DataFrame(params,columns='model RHmin RHmax intercept level slope shift interaction'.split()).to_csv(out/'parameters.csv',index=False)
prev=pd.read_csv('lag/split_sites.csv',dtype={'STATION':str}).set_index('STATION')
p=b[b.panel=='prior']
assert np.max(abs(p.common.values-prev.loc[p.STATION].ridgeCalFree.values))<.0001
b['ridge']=b.linear.clip(0,1)
b.to_csv(out/'cal_sites.csv',index=False)
rows=[]
for (panel,r),g in b.groupby(['panel','region']):
 y=g.matched.values;i,j=np.triu_indices(len(g),1)
 assert np.array_equal(rankdata(g.linear),rankdata(g.humidity))
 for k in ['equal','ridge','common','shift','humidity']:
  x=g[k].values;d=x-y
  v=np.sign((x[i]-x[j])*(y[i]-y[j]))[y[i]!=y[j]]
  rho=spearmanr(x,y).statistic if np.ptp(x)*np.ptp(y)>0 else np.nan
  rows.append([panel,r,k,len(g),g.known.sum(),g.rh.mean(),y.mean()*100,x.mean()*100,rho,((v+1)/2).mean(),100*abs(d).mean(),100*abs(d-d.mean()).mean(),100*abs(d.mean()),100*np.sqrt(np.mean(d*d))])
m=pd.DataFrame(rows,columns='panel region model n reports RH obs pred rho pair MAE localMAE biasAbs RMSE'.split())
m.to_csv(out/'cal_regions.csv',index=False)
summary=[]
for tag,t in [('new',m[m.panel=='new']),('prior',m[m.panel=='prior']),('dry',m[m.RH<lo]),('within',m[m.RH.between(lo,hi)]),('humid',m[m.RH>hi]),('lowFog',m[m.obs<1])]:
 for k,g in t.groupby('model'):
  summary.append([tag,k,len(g),g.n.sum(),g.reports.sum(),g.rho.notna().sum(),g.rho.mean() if g.rho.notna().all() else np.nan,*g[['pair','MAE','localMAE','biasAbs','RMSE']].mean()])
s=pd.DataFrame(summary,columns='set model regions n reports defined rho pair MAE localMAE biasAbs RMSE'.split())
s.to_csv(out/'cal_summary.csv',index=False)
print(s.round(4).to_string(index=False))
