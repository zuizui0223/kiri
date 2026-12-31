from pathlib import Path
import pandas as pd
import numpy as np
root=Path('path36')
p=pd.read_csv(root/'predictions.csv')
s=pd.read_csv(root/'scores.csv')
assert p.groupby(['site','cell']).obs.nunique().max()==1
for r in s.itertuples():
    g=p[(p.site==r.site)&(p.model==r.model)]
    h=g.h.values
    i,j=np.triu_indices(len(g),1)
    x=g.obs.values
    y=g.pred.values
    keep=(h[i]//50==h[j]//50)&(abs(x[i]-x[j])>1e-10)
    if r.scope=='strict':keep&=abs(h[i]-h[j])<=10
    i,j=i[keep],j[keep]
    ids=np.union1d(i,j) if r.scope=='strict' else np.arange(len(g))
    assert len(i)==r.pairs and len(ids)==r.cells
    assert np.isclose(abs(x[ids]-y[ids]).mean()*100,r.mae_pp)
    score=np.where(abs(y[i]-y[j])<=1e-10,.5,(x[i]-x[j])*(y[i]-y[j])>0)
    assert np.isclose(100*score.mean(),r.rank_pct)
print(pd.read_csv(root/'coverage.csv').to_string(index=False))
print(pd.read_csv(root/'summary.csv').round(5).to_string(index=False))
print(s.query("scope=='all'").round(4).to_string(index=False))
