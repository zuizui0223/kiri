from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from scipy.stats import rankdata,spearmanr
from itertools import combinations
out=Path('flow_out')
def read(path):return pd.read_csv(path,dtype={'STATION':str})
f=read('lag/inv_features.csv')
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
e=read(out/'events.csv.gz')
assert len(e)==113*96 and not e.duplicated(['STATION','time']).any()
e['month']=e.time.astype(str).str[4:6];e['hour']=e.time.astype(str).str[-2:]
e['moist']=e.flux/50
e['ascent']=np.arcsinh(e.lift/.1)
e['blocked']=1/(1+e.lowInv)
e['terrain']=e.moist*e.ascent
e['limited']=e.terrain*e.blocked
controls=['moist','terrain','limited']
features={'terrain':controls}
for name,wind,km in [('full','up',150),('short','up',75),('long','up',300),('reverse','reverse',150),('static','up',150)]:
 f=e[wind+str(km)]/km
 if name=='static':f=f.groupby(e.STATION).transform('mean')
 e[name+'F']=f
 features[name]=controls+[name+'F']
 for c in controls:
  e[name+c]=f*e[c];features[name].append(name+c)
features['marineOnly']=[c for c in features['full'] if c not in controls]
features['reverseOnly']=[c for c in features['reverse'] if c not in controls]
features['seaOnly']=['fullF','fullmoist']
features['noInv']=['moist','terrain','fullF','fullmoist','fullterrain']
cols=sorted(set(sum(features.values(),[])))
m=e.groupby(['STATION','month','hour'])[cols].mean().reset_index()
m['w']=m.hour.map({'09':1,'12':2,'18':1})
m[cols]=m[cols].mul(m.w,axis=0)
u=m.groupby(['STATION','month']).sum(numeric_only=True)
v=u[cols].div(u.w,axis=0).groupby(level=0).mean()
v=d[d.year==2024].merge(v,on='STATION',validate='1:1')
assert len(v)==113
v.to_csv(out/'site_inputs.csv',index=False)
def correction(a,b,keys,penalty):
 def center(t):return t[keys]-t.groupby('region')[keys].transform('mean')
 sd=center(a).std(ddof=0).replace(0,1)
 X=(center(a)/sd).clip(-3,3).values
 Z=(center(b)/sd).clip(-3,3).values
 pairs=[];offset=[];weights=[]
 for idx in a.groupby('region').indices.values():
  i,j=np.triu_indices(len(idx),1);i,j=idx[i],idx[j]
  sign=np.sign(a.matched.values[i]-a.matched.values[j])
  keep=sign!=0
  pairs.extend(((X[i]-X[j])*sign[:,None])[keep])
  offset.extend(((a.rankZ.values[i]-a.rankZ.values[j])*sign)[keep])
  weights.extend([1/keep.sum()]*keep.sum())
 P=np.array(pairs);w=np.array(weights)
 def loss(q):
  eta=P@q+offset
  return w@np.logaddexp(0,-eta)+penalty*(q@q)/2, -P.T@(w*expit(-eta))+penalty*q
 res=minimize(loss,np.zeros(len(keys)),jac=True,method='BFGS',options={'gtol':1e-7})
 assert np.linalg.norm(res.jac)<1e-5
 return normalize(b.rankZ.values+Z@res.x)
pred=[];rows=[]
for r,t in v.groupby('region'):
 a=v[v.region!=r]
 base=t.copy()
 for name in ['base',*features,'weak','strong']:
  b=base.copy()
  if name!='base':b['rankZ']=correction(a,b,features.get(name,features['full']),{'weak':.5,'strong':8}.get(name,2))
  x=fit(a,b,['sea150']+geom,False)
  base[name+'Pred']=x
  y=b.matched.values;i,j=np.triu_indices(len(y),1)
  q=np.sign((x[i]-x[j])*(y[i]-y[j]))[y[i]!=y[j]]
  err=100*(x-y)
  rows.append([r,name,len(x),b.sea150.mean(),100*y.mean(),spearmanr(x,y).statistic,((q+1)/2).mean(),abs(err).mean(),abs(err-err.mean()).mean()])
 pred.append(base)
pd.concat(pred).to_csv(out/'predictions.csv',index=False)
m=pd.DataFrame(rows,columns='region model n sea obs rho pair MAE localMAE'.split())
m.to_csv(out/'regions.csv',index=False)
assert abs(m[m.model=='base'].rho.mean()-.46145434)<1e-6
rng=np.random.default_rng(202412)
rows=[]
for tag,t in [('all',m),('coast',m[m.sea>=.1]),('inland',m[m.sea<.1]),('low',m[m.obs<1])]:
 for k,g in t.groupby('model'):
  diff=g.rho.values-t[t.model=='base'].rho.values
  ci=np.quantile(rng.choice(diff,(10000,len(g))).mean(1),[.025,.975])
  rows.append([tag,k,len(g),g.n.sum(),*g[['rho','pair','MAE','localMAE']].mean(),diff.mean(),*ci,(diff>1e-9).sum()])
s=pd.DataFrame(rows,columns='set model regions n rho pair MAE localMAE delta lo hi wins'.split())
s.to_csv(out/'summary.csv',index=False)
print(s[s.set=='all'].round(4).to_string(index=False))
q=e.groupby('region').up150.agg(['mean','max',lambda x:(x>0).mean()])
q.columns=['meanKm','maxKm','nonzero']
r=m.pivot(index='region',columns='model',values='rho')
q.join(r).to_csv(out/'exposure.csv')
