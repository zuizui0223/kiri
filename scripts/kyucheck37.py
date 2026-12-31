from pathlib import Path
import pandas as pd
import numpy as np
root=Path('test37')
p=pd.read_csv(root/'predictions.csv')
s=pd.read_csv(root/'scores.csv')
assert p.groupby(['site','cell','model']).pred.nunique().max()==1
for a in s.itertuples():
    t=p[(p.site==a.site)&(p.period==a.period)&(p.model==a.model)]
    i,j=np.triu_indices(len(t),1)
    z,y,v=t.height.to_numpy(),t.obs.to_numpy(),t.pred.to_numpy()
    check=(z[i]//50==z[j]//50)&(abs(y[i]-y[j])>1e-10)
    if a.scope=='strict':check &= abs(z[i]-z[j])<=10
    i,j=i[check],j[check]
    ids=np.arange(len(t)) if a.scope=='all' else np.union1d(i,j)
    assert len(ids)==a.cells and len(i)==a.pairs
    assert np.isclose(abs(v[ids]-y[ids]).mean()*100,a.mae_pp)
    assert np.isclose(100*np.where(abs(v[i]-v[j])<1e-8,.5,(v[i]-v[j])*(y[i]-y[j])>0).mean(),a.rank_pct)
print(pd.read_csv(root/'coverage.csv').to_string(index=False))
print(pd.read_csv(root/'summary.csv').query("model!='raw'").round(3).to_string(index=False))
print(pd.read_csv(root/'sites.csv').query("scope=='all' and model!='raw'").round(3).to_string(index=False))
