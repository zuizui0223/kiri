from scipy.stats import rankdata
import pandas as pd,numpy as np
s=pd.read_csv('repeat_sites.csv',dtype={'STATION':str}).sort_values(['year','STATION'])
models=['matched','daily','y','mci','flow','joint_p','single','soft','ridge','direct']
a,b=[v for _,v in s.groupby('year')]
assert list(a.STATION)==list(b.STATION) and len(a)==42
print(s.known.sum(),s.known.min(),s.known.max(),s.n.sum())
x=a[models].values;y=b[models].values
def norm(z):
 r=rankdata(z,axis=-2)
 r-=r.mean(-2,keepdims=True)
 return r/np.linalg.norm(r,axis=-2,keepdims=True)
def score(x,y):
 u,v=norm(x),norm(y)
 return np.stack([(u*v).sum(-2),(u*u[...,:1]).sum(-2),(v*v[...,:1]).sum(-2)],axis=-1)
r=score(x,y)
idx=np.random.default_rng(1218).integers(len(a),size=(3000,len(a)))
boot=score(x[idx],y[idx])
out=pd.DataFrame(index=models)
for k,c in enumerate(['repeat','test23','test24']):
 out[c]=r[:,k]
 out[c+'_lo'],out[c+'_hi']=np.nanquantile(boot[:,:,k],[.025,.975],axis=0)
 delta=boot[:,:,k]-boot[:,[3],k]
 out[c+'_vs_mci_lo'],out[c+'_vs_mci_hi']=np.nanquantile(delta,[.025,.975],axis=0)
pairs=[]
for (year,box),g in s.groupby(['year','box']):
 m=g[models].values
 i,j=np.where(m[:,0,None]>m[:,0])
 pairs.append(dict(year=year,box=box,n=len(i),**dict(zip(models,(.5+.5*np.sign(m[i]-m[j])).mean(0)))))
p=pd.DataFrame(pairs)
out['within']=np.average(p[models],weights=p.n,axis=0)
print(p.n.sum(),out.round(3).to_string())
p.to_csv('repeat_pairs.csv',index=False)
out.to_csv('repeat_scores.csv',float_format='%.5f')
