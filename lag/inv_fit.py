from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import rankdata,spearmanr
from itertools import combinations
out=Path('inv_out')
def read(path):return pd.read_csv(path,dtype={'STATION':str})
f=read(out/'features.csv')
coast=read('lag/inv_ocean.csv')
d=f.merge(coast.drop(columns=['lat','lon']),on=['STATION','region'],validate='1:1')
assert len(d)==160
def normalize(v):
 r=rankdata(v);return (r-r.mean())/r.std()
d['rankZ']=d.groupby('region').linear.transform(normalize)
d['logMean']=logit(d.groupby('region').equal.transform('mean'))
for radius in [75,150,300]:
 k='sea'+str(radius)
 d[k]=d.groupby('region')[k].transform('mean')
def fit(a,b,cols,interaction):
 def design(t):
  X=np.c_[np.ones(len(t)),t.logMean,t.rankZ]
  if not cols:return X
  v=t.groupby('region')[cols].transform('mean')
  w=((v-mu)/sd).clip(-2,2).values
  if interaction:w=np.c_[w,w[:,1:]*w[:,0,None]]
  return np.c_[X,w]
 if cols:
  z=a.groupby('region')[cols].mean()
  mu=z.mean();sd=z.std(ddof=0).replace(0,1)
 X=design(a);y=a.matched.values
 prior=np.zeros(X.shape[1]);prior[1]=1
 lam=np.r_[np.full(3,.1),np.full(X.shape[1]-3,2.5)]
 def fun(v):
  r=v-prior;eta=X@v
  return (np.logaddexp(0,eta)-y*eta).sum()+.5*(lam*r)@r,X.T@(expit(eta)-y)+lam*r
 f=minimize(fun,prior,jac=True,bounds=[(None,None),(0,None),(.00001,None)]+[(None,None)]*(X.shape[1]-3),method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500})
 assert f.success
 return expit(design(b)@f.x)
geom='strength lowInv highInv capped separated'.split()
models={'common':[],'strengthOnly':['strength'],'inversion':geom,'ocean':['sea150'],'add':['sea150']+geom,'interact':['sea150']+geom,'strict':['validInv','strongCap','separated'],'withMask':geom+['underInv','censored']}
for radius in [75,300]:
 for k in ['add','interact']:models[k+str(radius)]=['sea'+str(radius)]+geom
p=[]
v=d[d.year==2024]
for r,t in v.groupby('region'):
 for scheme,x in [('prior4',d[d.year==2023]),('other9',v[v.region!=r])]:
  assert not set(t.region)&set(x.region)
  b=t.copy();b['scheme']=scheme
  for k,cols in models.items():
   b[k]=fit(x,b,cols,k.startswith('interact'))
   assert np.array_equal(rankdata(b[k]),rankdata(b.linear))
  p.append(b)
p=pd.concat(p,ignore_index=True)
p.to_csv(out/'sites.csv',index=False)
rows=[]
for (scheme,r),t in p.groupby(['scheme','region']):
 y=t.matched.values
 for k in ['equal',*models]:
  x=t[k].values;e=(x-y)*100
  rows.append([scheme,r,k,len(y),t.sea150.mean(),y.mean()*100,x.mean()*100,spearmanr(x,y).statistic,abs(e).mean(),abs(e-e.mean()).mean(),abs(e.mean()),np.sqrt(np.mean(e**2))])
m=pd.DataFrame(rows,columns='scheme region model n sea obs pred rho MAE localMAE levelMAE RMSE'.split())
m['group']=np.where(m.sea>=.1,'coastal','inland')
m.to_csv(out/'regions.csv',index=False)
s=pd.concat([m,m.assign(group='all')]).groupby(['scheme','group','model']).agg({'region':'size','n':'sum',**{c:'mean' for c in ['rho','MAE','localMAE','levelMAE','RMSE']}})
s.to_csv(out/'summary.csv')
print(s.loc['other9'].round(3).to_string())
# Exact descriptive permutation contrast for fixed regional errors.
rows=[]
for scheme,g in m.groupby('scheme'):
 a=g.pivot(index='region',columns='model',values='MAE')
 coast=g.groupby('region').sea.mean().reindex(a.index).values>=.1
 for name,base in [('inversion','common'),('inversion','strengthOnly'),('add','ocean'),('interact','add'),('strict','common'),('withMask','common'),('interact75','add75'),('interact300','add300')]:
  u=(a[name]-a[base]).values
  def contrast(ix):return u[ix].mean()-u[~ix].mean()
  null=[contrast(np.isin(np.arange(len(u)),ix)) for ix in combinations(range(len(u)),coast.sum())]
  rows.append([scheme,name,base,u.mean(),u[coast].mean(),u[~coast].mean(),contrast(coast),np.mean(np.abs(null)>=abs(contrast(coast))-1e-12),(u[coast]<0).sum(),(u[~coast]<0).sum(),np.delete(u,a.index.get_loc('Hawaii')).mean()])
pd.DataFrame(rows,columns='scheme model baseline delta coastal inland contrast p winsC winsI noHawaii'.split()).to_csv(out/'differences.csv',index=False)
