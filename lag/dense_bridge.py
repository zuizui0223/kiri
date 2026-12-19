# Apply a common out-of-region fitted log-odds adjustment to each schedule.
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import logit,expit
from scipy.stats import rankdata
exec(Path('lag/dense_eval.py').read_text().split('def summarize')[0])
def center(x):
 return x-b.groupby('region')[x.name].transform('mean')
b['rankZ']=b.groupby('region').linear.transform(lambda x:(rankdata(x)-rankdata(x).mean())/rankdata(x).std())
b['level']=logit(b.groupby('region').equal.transform('mean'))
b['shift']=logit(b.allHours)-logit(b.legacy)
b['adj']=center(b['shift'])
def design(x):return np.c_[np.ones(len(x)),x.level,x.rankZ,x.adj]
fixed=np.zeros(len(b));slopes=np.zeros(len(b))
for r,tst in b.groupby('region'):
 tr=b[b.region!=r]
 X=design(tr);ytr=tr.annual.values
 def fun(q):
  e=X@q;u=q-[0,1,0,0]
  return (np.logaddexp(0,e)-ytr*e).sum()+.05*u@u,X.T@(expit(e)-ytr)+.1*u
 f=minimize(fun,[0,1,1,0],jac=True,bounds=[(None,None),(0,None),(.0001,None),(None,None)],method='L-BFGS-B')
 assert f.success
 fixed[tst.index]=design(tst)[:,:3]@f.x[:3]
 slopes[tst.index]=f.x[3]
rows=[]
rng=np.random.default_rng(20241219)
for n in [96,384,1464,2928,4392,'legacy','allHours']:
 if isinstance(n,int):
  edges=np.arange(n+1)*8784//n
  ids=rng.integers(edges[:-1],edges[1:],size=(300,n))
  P=np.stack([prob[:,ix].mean(1) for ix in ids])
 else:P=b[n].values[None,:]
 for r,g in b.groupby('region'):
  i=g.index
  d=logit(P[:,i])-logit(g.legacy.values)
  p=expit(fixed[i]+slopes[i]*(d-d.mean(1,keepdims=True)))
  a=rankdata(p,axis=1);a-=a.mean(1,keepdims=True)
  c=rankdata(g.annual);c-=c.mean()
  rho=(a@c)/np.sqrt((a*a).sum(1)*(c@c))
  e=100*(p-g.annual.values)
  rows.append([n,r,slopes[i][0],rho.mean(),abs(e).mean(),abs(e-e.mean(1,keepdims=True)).mean()])
u=pd.DataFrame(rows,columns='sample region slope rho MAE localMAE'.split())
u.to_csv(out/'bridge.csv',index=False)
print(u.groupby('sample',sort=False).mean(numeric_only=True))
