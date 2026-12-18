import pandas as pd,numpy as np
from scipy.stats import spearmanr
from pathlib import Path
out=Path('ext_out')
b=pd.read_csv(out/'sites.csv')
rng=np.random.default_rng(4718)
rows=[]
for label,a in [('mount',b[b.mount]),('complete',b[b.mount&(b.nc==36)])]:
 for r,g in a.groupby('region'):
  if len(g)<3:continue
  y=g.matched.values
  i,j=np.triu_indices(len(y),1)
  for key in ['equal','raw']:
   x=g[key].values
   t=np.sign((y[i]-y[j])*(x[i]-x[j]))[y[i]!=y[j]]
   rows.append([label,r,key,len(y),spearmanr(y,x).statistic,((1+t)/2).mean()])
m=pd.DataFrame(rows,columns='set region model n rho pair'.split())
m.to_csv(out/'rank.csv',index=False)
for label,f in m.groupby('set'):
 for metric in ['rho','pair']:
  u=f.pivot(index='region',columns='model',values=metric)
  v=u.raw-u.equal
  print(label,metric,u.mean().to_dict(),np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975]),'omit-one',((v.sum()-v)/(len(v)-1)).min())
