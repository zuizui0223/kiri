import pandas as pd,numpy as np
from scipy.stats import rankdata
d=pd.read_csv('sites.csv',dtype={'STATION':str})
assert len(d)==92 and d.n.sum()==8166
models=list(d.columns[4:-1])
x=d[['y']+models].values
def rho(x):
 z=rankdata(x,axis=0)
 z-=z.mean(0)
 z/=np.linalg.norm(z,axis=0)
 return z[:,0]@z[:,1:]
groups=list(d.groupby('STATION').indices.values())
rng=np.random.default_rng(1218)
draws=np.array([rho(x[np.concatenate([groups[j] for j in idx])]) for idx in rng.integers(len(groups),size=(3000,len(groups)))])
pairs=[]
for (yr,b),g in d.groupby(['year','box']):
 a=g[['y']+models].values
 i,j=np.where(a[:,0,None]>a[:,0])
 pairs.append(dict(year=yr,box=b,n=len(i),**dict(zip(models,(.5+.5*np.sign(a[i,1:]-a[j,1:])).mean(0)))))
p=pd.DataFrame(pairs)
p.to_csv('within.csv',index=False)
out=pd.DataFrame(dict(model=models,rho=rho(x),mae_pp=100*np.mean(abs(x[:,1:]-x[:,0,None]),0),within=np.average(p[models],axis=0,weights=p.n)))
out.loc[0,'mae_pp']=np.nan
for m in ['mci','flow','single','equal']:
 delta=draws-draws[:,[models.index(m)]]
 out[m+'_lo'],out[m+'_hi']=np.quantile(delta,[.025,.975],axis=0)
out.to_csv('scores.csv',index=False,float_format='%.5f')
print(out.round(3).to_string(index=False))
