from pathlib import Path
source=Path('lag/annual_hier.py').read_text()
exec(source.split('models=')[0])
exec('def stats('+source.split('def stats(')[1].split('def boot')[0])
out=Path('ext_out')
train=d[d.year==2023]
a=pd.concat([station(train[train.region!=h],train[train.region==h]) for h in sorted(train.region.unique())],ignore_index=True)
assert len(a)==47
from scipy.special import logit
from scipy.optimize import brentq,minimize
from scipy.stats import rankdata
out=Path('split_out');out.mkdir(exist_ok=True)
b=pd.read_csv('lag/ext_sites.csv',dtype={'STATION':str}).query('mount').groupby('region').filter(lambda t:len(t)>=3).reset_index(drop=True)
assert len(b)==64 and b.known.sum()==58534 and not set(b.STATION)&set(train.STATION) and b.km.min()>=100
assert np.allclose(solve(a,b,F,10,False),b.ridge)
def score(x,t):
 sc=StandardScaler().fit(x[F])
 X=sc.transform(x[F]);Z=sc.transform(t[F])
 pairs=[];weights=[]
 for ids in x.groupby('region').indices.values():
  i,j=np.triu_indices(len(ids),1)
  i,j=ids[i],ids[j]
  s=np.sign(x.matched.values[i]-x.matched.values[j])
  q=((X[i]-X[j])*s[:,None])[s!=0]
  pairs.extend(q);weights.extend([1/len(q)]*len(q))
 P=np.array(pairs);w=np.array(weights)
 fit=LogisticRegression(C=1,fit_intercept=False,tol=1e-10,max_iter=500).fit(np.r_[P,-P],np.repeat([1,0],len(P)),sample_weight=np.tile(w,2)*len(x)/(2*w.sum()))
 return fit.decision_function(Z),Ridge(alpha=10).fit(X,x.matched).predict(Z)
# Leave a whole region out of BOTH tiers before predicting calibration scores.
fold=[]
for r in sorted(train.region.unique()):
 tr=train[train.region!=r]
 x=pd.concat([station(tr[tr.region!=h],tr[tr.region==h]) for h in sorted(tr.region.unique())],ignore_index=True)
 t=a[a.region==r].copy()
 t['rankScore'],t['linear']=score(x,t)
 fold.append(t)
o=pd.concat(fold,ignore_index=True)
b['rankScore'],b['linear']=score(a,b)
assert np.allclose(b.linear,b.raw)
def normalize(g):
 z=rankdata(g);return (z-z.mean())/z.std()
def scaled(t,key):return t.groupby('region')[key].transform(normalize).values
def anchored(t,z,slope):
 p=np.empty(len(t))
 for ids in t.groupby('region').indices.values():
  mu=t.equal.values[ids].mean()
  k=brentq(lambda v:expit(v+slope*z[ids]).mean()-mu,-100,100)
  p[ids]=expit(k+slope*z[ids])
 return p
params=[]
for key,name in [('rankScore','rankCal'),('linear','ridgeCal'),('equal','equalCal')]:
 z=scaled(o,key);u=scaled(b,key)
 def grad(s):
  return np.dot(anchored(o,z,s)-o.matched.values,z)+.1*s
 slope=brentq(grad,0,10) if grad(0)<0 else 0
 b[name]=anchored(b,u,slope)
 params.append([name,0,1,slope])
 # Alternative: estimate absolute level response on out-of-region predictions.
 def design(t,v):return np.c_[np.ones(len(t)),logit(t.groupby('region').equal.transform('mean')),v]
 X=design(o,z);y=o.matched.values
 def loss(v):
  d=v-[0,1,0]
  return (np.logaddexp(0,X@v)-y*(X@v)).sum()+.05*d@d,X.T@(expit(X@v)-y)+.1*d
 fit=minimize(loss,[0,1,0],jac=True,bounds=[(None,None),(0,None),(0,None)],method='L-BFGS-B')
 assert fit.success
 b[name+'Free']=expit(design(b,u)@fit.x)
 params.append([name+'Free',*fit.x])
pd.DataFrame(params,columns=['model','intercept','level','slope']).to_csv(out/'params.csv',index=False)
o.to_csv(out/'crossfit.csv',index=False);b.to_csv(out/'sites.csv',index=False)
rows=[]
for r,g in b.groupby('region'):
 for k in ['equal','ridge']+[p[0] for p in params]:
  y=g.matched.values;x=g[k].values
  rows.append([r,k,len(g),100*y.mean(),100*x.mean(),*stats(y,x),100*np.sqrt(((y-x)**2).mean())])
m=pd.DataFrame(rows,columns='region model n obs pred rho pair localMAE MAE meanError RMSE'.split())
m.to_csv(out/'regions.csv',index=False)
rng=np.random.default_rng(64);rows=[]
for label,t in [('all',m),('low',m[m.obs<1])]:
 for k,v in t.groupby('model'):
  for metric in ['rho','pair','localMAE','MAE','meanError','RMSE']:
   u=v[metric].values;dlt=u-t[t.model=='equal'][metric].values
   ci=np.quantile(rng.choice(dlt,(10000,len(u))).mean(1),[.025,.975])
   rows.append([label,k,metric,len(u),u.mean(),dlt.mean(),*ci])
s=pd.DataFrame(rows,columns='set model metric regions value delta lo hi'.split())
s.to_csv(out/'summary.csv',index=False)
print(s.pivot(index=['set','model'],columns='metric',values='value').round(4))
low=m.loc[m.obs<1,'region'].unique()
assert set(low)=={'Arizona','NewMexico','Utah'}
sensitivity=[]
for tag,t in [('complete',b[b.nc==36])]+[('drop_'+r,b[b.region!=r]) for r in low]:
 for name in ['equal','rankCalFree','ridgeCalFree','equalCalFree']:
  z=[stats(g.matched.values,g[name].values) for r,g in t.groupby('region') if r in low]
  sensitivity.append([tag,name,len(t[t.region.isin(low)]),*np.mean(z,axis=0)])
pd.DataFrame(sensitivity,columns='set model n rho pair localMAE MAE meanError'.split()).to_csv(out/'sensitivity.csv',index=False)
assert np.isfinite(b.rankCalFree).all() and b.rankCalFree.between(0,1,inclusive='neither').all()
