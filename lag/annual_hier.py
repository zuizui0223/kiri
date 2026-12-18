from pathlib import Path
import pandas as pd,numpy as np,io,base64,zlib
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
out=Path('annual_out');out.mkdir(exist_ok=True)
s=[Path('lag/moe_part%d.txt'%i).read_text().strip() for i in range(8)]
b=['']*sum(map(len,s))
for j,t in enumerate(s):b[j::8]=t
d=pd.read_csv(io.BytesIO(zlib.decompress(base64.b64decode(''.join(b)))),dtype={'STATION':str})
d['year']=d.slot.str[:4].astype(int)
assert len(d)==9537 and d.STATION.nunique()==54
peak='72613014755'
# Expert training weights are fixed before fitting. No event labels or station IDs.
d['rise']=np.maximum(0,d.slope)*d.speed*np.exp(-d.lcl/250)
d['ridge']=expit(-d.v3/30)*np.tanh(d.rise/.1)
d['pool']=d.night*expit(d.v3/30)*expit((4-d.speed)/1.5)*expit(d.nd2/.0001)
d['cloud']=.08+d.mci.clip(0,1)
G=['ridge','pool','cloud']
d[G]=d[G].div(d[G].sum(axis=1),axis=0)
assert np.allclose(d[G].sum(axis=1),1)
d['windRidge']=-np.arcsinh(d.v3/50)*(d.speed>=7)*d.rh
for c in ['v1','v3','v10']:d[c]=np.arcsinh(d[c]/50)
C='z v1 v3 v10 relief night speed slope rh lcl nd2 mci sin cos rise windRidge ridge pool cloud'.split()
from scipy.stats import rankdata
def expert(a,b):
 assert not set(a.region)&set(b.region)
 scale=StandardScaler().fit(a[C])
 X=scale.transform(a[C]);Z=scale.transform(b[C])
 def fit(w):
  m=LogisticRegression(C=.1,max_iter=1500,tol=1e-8).fit(X,a.fog,sample_weight=w/w.mean())
  return m.predict_proba(Z)[:,1]
 return np.column_stack([fit(a[k].values) for k in G])
from sklearn.linear_model import Ridge
ref=pd.read_csv('lag/annual_ref.csv',dtype={'STATION':str})
assert len(ref)==94 and ref.known.sum()==86434 and ref.STATION.nunique()==47
F=['equal','z','v3','relief','rise','rh','mci']
def station(train,test):
 b=test.copy()
 b['equal']=expert(train,b).mean(1)
 b['month']=b.slot.str[5:7];b['hour']=b.slot.str[11:13]
 idx=['STATION','year','region']
 m=b.groupby(idx+['month','hour'])[F].mean().reset_index()
 m['w']=m.hour.map({'09':1,'12':2,'18':1})
 assert m.w.notna().all()
 m[F]=m[F].mul(m.w,axis=0)
 u=m.groupby(idx+['month']).sum(numeric_only=True)
 v=u[F].div(u.w,axis=0).groupby(level=idx).mean().reset_index()
 v['nc']=m.groupby(idx).size().values
 return v.merge(ref,on=idx,validate='1:1')
def solve(a,b,cols,alpha,hier,link=False):
 x=a[cols];z=b[cols];y=a.matched
 if hier:
  # Group intercepts and a shared between-region slope, with ridge shrinkage.
  mu=a.groupby('region')[['equal','matched']].mean()
  base=Ridge(alpha=1).fit(StandardScaler().fit_transform(mu[['equal']]),mu.matched)
  center=base.predict(StandardScaler().fit(mu[['equal']]).transform(b[['equal']].mean().to_frame().T))[0]
  x=x-x.groupby(a.region).transform('mean');z=z-z.mean()
  y=y-y.groupby(a.region).transform('mean')
 scale=StandardScaler().fit(x);X=scale.transform(x);Z=scale.transform(z)
 if hier:
  # Partially pooled slopes. New region gets only the shared slope.
  W=np.hstack([X]+[X*(a.region.values==r)[:,None]/2 for r in sorted(a.region.unique())])
  fit=Ridge(alpha=alpha,fit_intercept=False).fit(W,y)
  eta=center+Z@fit.coef_[:len(cols)]
  return eta if link else np.clip(eta,0,1)
 return np.clip(Ridge(alpha=alpha).fit(X,y).predict(Z),0,1)
models=['equal','pooled','hier','hierEqual','weak','strong','logHier']
pred=[]
for tag,source,year in [('main',d,2024),('trim',d[d.STATION!=peak],2024),('reverse',d,2023)]:
 for r in sorted(d.region.unique()):
  train=source[(source.region!=r)&(source.year!=year)]
  b=station(train,source[(source.region==r)&(source.year==year)])
  a=pd.concat([station(train[train.region!=h],train[train.region==h]) for h in sorted(train.region.unique())],ignore_index=True)
  assert not set(a.STATION)&set(b.STATION) and (a.year!=year).all()
  assert (b.nc==b.cells).all() and (a.nc==a.cells).all()
  for name,cols,alpha in [('pooled',F,10),('hier',F,10),('hierEqual',['equal'],10),('weak',F,1),('strong',F,100)]:
   b[name]=solve(a,b,cols,alpha,name!='pooled')
  # Exploratory bounded link, fixed continuity correction for zeros.
  from scipy.special import logit
  aa=a.copy();bb=b.copy()
  aa['matched']=logit((a.matched*a.known+.5)/(a.known+1))
  for q in (aa,bb):q['equal']=logit(q.equal.clip(1e-6,1-1e-6))
  b['logHier']=expit(solve(aa,bb,F,10,True,True))
  b['set']=tag;pred.append(b)
p=pd.concat(pred,ignore_index=True)
assert len(p)==140 and not p.duplicated(['set','STATION']).any()
p.to_csv(out/'sites.csv',index=False)
rng=np.random.default_rng(4718)
def stats(y,x):
 i,j=np.triu_indices(len(x),1)
 v=np.sign((y[i]-y[j])*(x[i]-x[j]))[y[i]!=y[j]]
 return [spearmanr(y,x).statistic,((v+1)/2).mean(),100*abs((y-y.mean())-(x-x.mean())).mean(),100*abs(y-x).mean(),100*abs(y.mean()-x.mean())]
def boot(y,x):
 def ranks(z):
  t=rankdata(z,axis=1);return t-t.mean(1,keepdims=True)
 a,b=ranks(y),ranks(x)
 with np.errstate(invalid='ignore'):
  rho=(a*b).sum(1)/np.sqrt((a*a).sum(1)*(b*b).sum(1))
 e=y-x
 return np.c_[rho,100*abs(e-e.mean(1,keepdims=True)).mean(1)]
rows=[];bounds=[]
for tag,t in list(p.groupby('set'))+[('12mo',p[(p.set=='main')&p.STATION.isin(ref.groupby('STATION').months.min().loc[lambda x:x==12].index)])]:
 draws={k:[] for k in ['hier','pooled','logHier']}
 for r,b in t.groupby('region'):
  y=b.matched.values
  for k in models:rows.append([tag,r,k,len(b),b.known.sum(),*stats(y,b[k].values)])
  ix=rng.integers(len(y),size=(5000,len(y)))
  refboot=boot(y[ix],b.equal.values[ix])
  for key in draws:draws[key].append(boot(y[ix],b[key].values[ix])-refboot)
 for key in draws:
  delta=np.mean(draws[key],axis=0)
  for i,k in enumerate(['rho','localMAE']):
   bounds.append([tag,key,k,np.isfinite(delta[:,i]).sum(),*np.nanquantile(delta[:,i],[.025,.975])])
m=pd.DataFrame(rows,columns='set region model n reports rho concordance localMAE MAE meanError'.split())
m.to_csv(out/'regions.csv',index=False)
s=m.groupby(['set','model']).agg({'n':'sum','reports':'sum',**{k:'mean' for k in m.columns[5:]}})
s.to_csv(out/'metrics.csv')
pd.DataFrame(bounds,columns='set model metric valid lo hi'.split()).to_csv(out/'bounds.csv',index=False)
print(s.round(4))
