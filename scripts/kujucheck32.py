"""Recheck paired scores and attribution from the exported Kuju tables."""
import pandas as pd
import numpy as np
from pathlib import Path
root=Path('eval32')
m=pd.read_csv(root/'cells.csv').set_index('cell')
a=pd.read_csv(root/'audit.csv')
assert a.band_drift.max()<1e-10 and a.area_drift.max()<1e-10
assert np.all(a.n==36833)
p=pd.read_csv(root/'pairs.csv')
pred=pd.read_csv(root/'predictions.csv')
s=pd.read_csv(root/'scores.csv')
assert np.allclose(np.where(abs(p.obs)<1e-10,np.nan,np.where(abs(p.pred)<1e-10,.5,(p.obs*p.pred>0).astype(float))),p.hit,equal_nan=True)
rows=[]
for (yr,method),g in p.groupby(['year','method']):
    q=pred[(pred.method==method)&(pred.year==yr)]
    r=s[(s.scope=='all')&(s.year==yr)&(s.method==method)].iloc[0]
    assert np.isclose(g.hit.mean(),r['rank'])
    assert np.isclose(abs(q.pred-q.obs).mean()*100,r.mae_pp)
    for k in [0,3,-1]:
        x=g.a.map(m.cluster)
        y=g.b.map(m.cluster)
        sub=g[((x==k)|(y==k)) if k>=0 else ((x<0)&(y<0))]
        rows.append([yr,method,k,len(sub),sub.hit.count(),sub.hit.mean()])
out=pd.DataFrame(rows,columns='year method cluster pairs non_tie rank'.split())
out.to_csv(root/'attribution.csv',index=False)
print(out.groupby(['cluster','method'])['rank'].mean())
print(a[['area_drift','band_drift']].max())
