import numpy as np,pandas as pd
from scipy.stats import rankdata
s=pd.read_csv('external.csv',dtype={'STATION':str})
assert len(s)==188 and s.STATION.nunique()==94
models=['mci','humidity','h_pair','mci_cal','met','flow9']
u=s.groupby(['region','STATION'])[models+['observed']].mean().reset_index()
rng=np.random.default_rng(1218)
rows=[]
for reg,d in [('all',u)]+list(u.groupby('region'))+list(s.groupby('year')):
 x=d[['observed']+models].values
 def rho(x):
    z=rankdata(x,axis=-2)
    z-=z.mean(axis=-2,keepdims=True)
    z/=np.linalg.norm(z,axis=-2,keepdims=True)
    return (z[...,:1]*z[...,1:]).sum(axis=-2)
 r=rho(x)
 b=rho(x[rng.integers(len(x),size=(4000,len(x)))])
 for j,m in enumerate(models):
    lo,hi=np.nanquantile(b[:,j]-b[:,0],[.025,.975])
    rows.append(dict(region=reg,n=len(x),model=m,rho=r[j],delta=r[j]-r[0],lo=lo,hi=hi,obs=100*x[:,0].mean(),pred=100*x[:,j+1].mean() if j else np.nan,mae=100*np.abs(x[:,0]-x[:,j+1]).mean() if j else np.nan))
out=pd.DataFrame(rows)
out.to_csv('transfer.csv',index=False,float_format='%.5f')
print(out.pivot(index='region',columns='model',values='rho').round(3))
print(out.head(6).round(3))
print(out.iloc[6:30].groupby('model')[['rho','mae']].mean().round(3))
print(out[out.model=='flow9'].round(3))
