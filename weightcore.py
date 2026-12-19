import pandas as pd,numpy as np,glob,os
from scipy.stats import rankdata
os.makedirs('out',exist_ok=True)
ref=pd.read_csv('ref/stations.csv',dtype={'key':str})
r=ref[ref.strict&(ref.area=='Alps')].sort_values('key').set_index('key')
assert len(r)==9
def weights(d):
 c=np.clip(d.contact.fillna(0).values,0,1)
 u=np.clip(d.upper.values,0,1)
 return dict(raw=np.ones(len(c)),hard=(c>=.1)*1.,surface=c,soft=c*(1-u))
def fit(d):
 d=d[d.key.isin(r.index)].copy()
 assert np.isfinite(d.delta).all() and np.isfinite(d.upper).all()
 out=r[['cif_day','fog','humid','low','sector']].copy()
 out['base']=out.cif_day
 for k,w in weights(d).items():
  s=pd.DataFrame(dict(key=d.key,w=w,sq=w*w,v=w*d.delta)).groupby('key').sum().reindex(r.index,fill_value=0)
  ess=s.w**2/s.sq.replace(0,np.nan)
  out[k]=out.base*(1+s.v/(5+s.w))
  out[k+'_ess']=ess.fillna(0)
  out[k+'_mass']=s.w
  if k=='soft':
   out['ess']=out.base*(1+(s.v/s.w.replace(0,np.nan)*ess/(5+ess)).fillna(0))
 return out
def score(y,p,g=None):
 y,p=np.asarray(y)*100,np.asarray(p)*100
 if g is None:g=np.zeros(len(p))
 err=p-y
 for v in np.unique(g):
  j=g==v;err[j]-=err[j].mean()
 i,j=np.triu_indices(len(y),1)
 keep=(g[i]==g[j])&(y[i]!=y[j])
 ok=((p[i]-p[j])*(y[i]-y[j]))[keep]
 rho=np.corrcoef(rankdata(y),rankdata(p))[0,1]
 return [np.mean(err**2)**.5,rho,(ok>0).sum()+.5*(ok==0).sum(),len(ok)]
def diagnostics(a,y,tag):
 p=a.base.to_numpy();q=a.soft.to_numpy();v=np.asarray(a[y])
 n=len(v);flips=(np.arange(2**n)[:,None]>>np.arange(n))&1
 P=np.where(flips,p,q);Q=np.where(flips,q,p)
 def rho(x):
  u=rankdata(x,axis=1);t=rankdata(v)
  return (u-u.mean(1,keepdims=True))@(t-t.mean())/n/u.std(1)/t.std()
 for name,x in [('rmse',100*((P-v).std(1)-(Q-v).std(1))),('rho',rho(P)-rho(Q))]:
  print('swap',tag,y,name,round(x[0],5),np.mean(abs(x)>=abs(x[0])-1e-10))
 dif=[]
 for key in a.index:
  b=a.drop(key)
  dif.append(np.subtract(score(b[y],b.soft),score(b[y],b.base))[:2])
 print('drop',tag,y,np.min(dif,axis=0),np.max(dif,axis=0))
