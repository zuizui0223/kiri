from pathlib import Path
import pandas as pd,numpy as np,io,base64,zlib
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
out=Path('gate_out');out.mkdir(exist_ok=True)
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
from scipy.special import softmax
from scipy.optimize import minimize
from scipy.stats import rankdata
gatecols='v3 relief night speed rh lcl nd2 mci rise'.split()
keys=['equal','learned','weak','strong','constant','event','fixed']
def expert(a,b):
 assert not set(a.region)&set(b.region)
 scale=StandardScaler().fit(a[C])
 X=scale.transform(a[C]);Z=scale.transform(b[C])
 def fit(w):
  m=LogisticRegression(C=.1,max_iter=1500,tol=1e-8).fit(X,a.fog,sample_weight=w/w.mean())
  return m.predict_proba(Z)[:,1]
 return np.column_stack([fit(a[k].values) for k in G])
def features(x,scale):
 return np.column_stack((np.ones(len(x)),scale.transform(x[gatecols]).clip(-3,3)))
pred=[];pars=[];folds=[]
for run in ['main','trim']:
 a=d if run=='main' else d[d.STATION!=peak]
 for region in sorted(a.region.unique()):
  tr=a[(a.region!=region)&(a.year==2023)].reset_index(drop=True)
  te=a[(a.region==region)&(a.year==2024)].copy()
  P=np.full((len(tr),3),np.nan)
  for reg,b in tr.groupby('region'):
   sub=tr[tr.region!=reg]
   P[b.index]=expert(sub,b)
   folds.append([run,region,reg,len(sub),sub.fog.sum(),len(b),len(te)])
  assert np.isfinite(P).all()
  Q=expert(tr,te)
  scale=StandardScaler().fit(tr[gatecols]);X=features(tr,scale);Z=features(te,scale)
  idx,stations=pd.factorize(tr.STATION)
  n=np.bincount(idx);y=tr.fog.values
  obs=np.bincount(idx,y)/n
  pairs=[]
  for _,g in tr.groupby('region'):
   s=np.unique(idx[g.index]);i,j=np.where(obs[s,None]>obs[s][None,:])
   assert len(i)
   pairs.append((s[i],s[j]))
  te['equal']=Q.mean(axis=1)
  te['fixed']=(Q*te[G].values).sum(1)
  for name,pen in [('learned',.01),('weak',.001),('strong',.1),('constant',.01),('event',.01)]:
   x,z=(X[:,:1],Z[:,:1]) if name=='constant' else (X,Z)
   def loss(theta):
    w=softmax(x@theta.reshape(-1,3),axis=1)
    p=(P*w).sum(1)
    if name=='event':
     u=np.clip(p,1e-12,1-1e-12)
     val=-(y*np.log(u)+(1-y)*np.log1p(-u)).mean()
     grad=(u-y)/(u*(1-u)*len(y))
    else:
     r=np.bincount(idx,p)/n+.001
     val=0.;dr=np.zeros_like(r)
     for i,j in pairs:
      diff=np.log(r[j])-np.log(r[i])
      val+=np.logaddexp(0,diff).mean()/len(pairs)
      deriv=expit(diff)/(len(i)*len(pairs))
      np.add.at(dr,i,-deriv);np.add.at(dr,j,deriv)
     grad=(dr/(r*n))[idx]
    grad=(x.T@(grad[:,None]*w*(P-p[:,None]))).ravel()
    return val+.5*pen*theta@theta,grad+pen*theta
   opt=minimize(loss,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B',options={'maxiter':500,'gtol':1e-8,'ftol':1e-12})
   assert opt.success,opt.message
   B=opt.x.reshape(-1,3);weights=softmax(z@B,axis=1)
   te[name]=(weights*Q).sum(1)
   for term,vals in zip(['intercept']+gatecols,B):pars.append([run,region,name,term,*vals])
   if name=='learned':
    for j,k in enumerate(G):te['w_'+k]=weights[:,j];te['p_'+k]=Q[:,j]
  pred.append(te.assign(run=run))
r=pd.concat(pred,ignore_index=True)
r.to_csv(out/'events.csv.gz',index=False)
pd.DataFrame(pars,columns=['run','excluded','model','term']+G).to_csv(out/'parameters.csv',index=False)
pd.DataFrame(folds,columns='run excluded inner train cases validation test'.split()).to_csv(out/'folds.csv',index=False)
q=r.groupby(['run','region','STATION'])[['fog']+keys+['w_'+k for k in G]].mean().reset_index()
q['n']=r.groupby(['run','region','STATION']).size().values
q.to_csv(out/'sites.csv',index=False)
rng=np.random.default_rng(54);results=[];bounds=[]
def scores(y,x):
 y=y*100;x=x*100
 ry=rankdata(y,axis=1);rx=rankdata(x,axis=1)
 ry-=ry.mean(1,keepdims=True);rx-=rx.mean(1,keepdims=True)
 with np.errstate(invalid='ignore',divide='ignore'):
  rho=(ry*rx).sum(1)/np.sqrt((ry**2).sum(1)*(rx**2).sum(1))
 diff=x-y
 i,j=np.triu_indices(x.shape[1],1)
 correct=np.sign(x[:,i]-x[:,j])*np.sign(y[:,i]-y[:,j])
 mask=y[:,i]!=y[:,j]
 with np.errstate(invalid='ignore'):
  concord=((.5+.5*correct)*mask).sum(1)/mask.sum(1)
 return np.array([rho,concord,abs(diff-diff.mean(1,keepdims=True)).mean(1),abs(diff).mean(1)])
for run,h in q.groupby('run'):
 acc=[]
 for region,g in h.groupby('region'):
  ix=np.vstack([np.arange(len(g)),rng.integers(len(g),size=(5000,len(g)))])
  sc=np.stack([scores(g.fog.values[ix],g[k].values[ix]) for k in keys])
  acc.append((region,sc))
 acc.append(('macro',np.mean([v for _,v in acc],axis=0)))
 for region,sc in acc:
  for k,x in zip(keys,sc):
   results.append([run,region,k,*x[:,0]])
   if k=='equal':continue
   for metric,row in zip(['rho','concord','centered_mae','mae'],x-sc[0]):
    bounds.append([run,region,k,metric,row[0],*np.nanquantile(row[1:],[.025,.975]),np.isfinite(row[1:]).sum()])
m=pd.DataFrame(results,columns='run region model rho concord centered_mae mae'.split())
m.to_csv(out/'metrics.csv',index=False)
pd.DataFrame(bounds,columns='run region model metric delta lo hi valid'.split()).to_csv(out/'bounds.csv',index=False)
print(m.query("region=='macro' or (run=='main' and model in ['equal','learned'])").round(4).to_string(index=False))
