import numpy as np,pandas as pd
from pathlib import Path
out=Path('moe_out')
d=pd.read_csv(out/'sites.csv')
rng=np.random.default_rng(150)
rows=[]
for (run,phase),g in d.groupby(['run','phase']):
 x=g.reset_index(drop=True)
 ix=np.hstack([rng.choice(q.index,(5000,len(q))) for _,q in x.groupby('region')])
 for key in ['single','moe']:
  delta=100*((x.equal-x.fog).abs()-(x[key]-x.fog).abs())
  rows.append([run,phase,key,len(x),sum(delta<0),delta.mean(),*np.quantile(delta.values[ix].mean(1),[.025,.975])])
r=pd.DataFrame(rows,columns='run phase ref n equal_better delta_mae lo hi'.split())
r.to_csv(out/'equal.csv',index=False)
print(r.round(4).to_string(index=False))
