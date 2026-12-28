"""Run in the output directory of external17.py. Descriptive range bootstrap."""
import numpy as np,pandas as pd
s=pd.read_csv("sites.csv")
s=s[(s.massif!="outside")&(s.groupby("massif").station.transform("size")>=3)]
out=[]
for name,cols in [('V17',['v17','v17']),('matched40',['matcham','matchpm'])]:
 for mode in ('fixed','contrast_only'):
  rows=[]
  for area,w in s.groupby('massif'):
   y=w[['9','15']].values
   p=w[['am','pm']].values
   b=w[cols].values
   if mode=='contrast_only':
    p=np.clip(p-p.mean(1,keepdims=True)+b.mean(1,keepdims=True),0,1)
   def rho(x):return np.mean([pd.Series(x[:,i]).rank().corr(pd.Series(y[:,i]).rank()) for i in [0,1]])
   rows.append([100*(abs(p-y)-abs(b-y)).mean(),rho(p)-rho(b)])
  r=np.array(rows)
  a=r[np.random.default_rng(170).integers(len(r),size=(10000,len(r)))].mean(1)
  v=np.quantile(a,[.025,.975],axis=0)
  out.append(dict(ref=name,candidate=mode,areas=len(r),joint=int(((r[:,0]<-1e-9)&(r[:,1]>1e-9)).sum()),mae_delta=r[:,0].mean(),mae_lo=v[0,0],mae_hi=v[1,0],rho_delta=r[:,1].mean(),rho_lo=v[0,1],rho_hi=v[1,1]))
d=pd.DataFrame(out)
print(d.round(4).to_string(index=False))
d.to_csv('paired.csv',index=False)
