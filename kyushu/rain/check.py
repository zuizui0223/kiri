import pandas as pd,numpy as np
w=pd.read_csv('rain/weather.csv')
assert np.allclose(w.hits/w.eligible,w.fraction)
for k in w.scenario.unique():
 a=pd.read_csv('rain/local_'+k+'.csv')
 assert len(a)==5997 and not a.duplicated(['x','y']).any()
 assert (a.hit<=a.wet_hours).all() and (a.hit<=a.free_hours).all()
 assert (a.gain<=a.rain_gap).all() and (a.gain>=0).all()
 assert np.allclose(a.excess,a.hit-a.shifted)
 assert (a.free_hours<=744-a.rain_hours).all()
 for region,b in a.groupby('region'):
  v=w[(w.region==region)&(w.scope=='all')&(w.scenario==k)].iloc[0]
  assert v.hits==b.hit.sum() and v.eligible==b.free_hours.sum()
r=pd.read_csv('rain/results.csv')
assert len(r)==66 and r.auc1.between(0,1).all()
assert np.allclose(100*(1-r.loss1/r.loss0),r.gain_pct,atol=.0001)
assert set(r[r.scenario=='pooled'].n)=={3875,92}
print('PASS')
