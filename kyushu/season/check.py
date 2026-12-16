import pandas as pd,numpy as np
def read(n):return pd.read_csv('season/'+n+'.csv')
r=read('results');t=read('rotate');u=read('robust')
assert len(r)==144 and len(t)==96 and len(u)==42
for f in [r,t]:
 assert np.allclose(f.total_pct,100*(1-f.loss_int/f.loss_base),atol=.0001)
 assert f.loc[f.cases==0,'auc_int'].isna().all()
for k in [0,12]:
 for row in t[t.scenario==k].itertuples():
  v=r[(r.region==row.region)&(r.taxon==row.taxon)&(r.scenario==('peak' if k==0 else 'lowrain'))]
  assert np.isclose(v.total_pct.item(),row.total_pct)
for row in u.query("stage==2 and variant=='default'").itertuples():
 v=r[(r.region=='Kyushu')&(r.taxon==row.taxon)&(r.scenario==row.month)]
 assert np.isclose(v.total_pct.item(),row.gain)
assert read('support').cases.sum()==21 and read('support').n.sum()==905
print('PASS')
