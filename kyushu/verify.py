import pandas as pd,numpy as np
d=pd.read_csv('points.csv.gz')
assert d.key.is_unique
raw=pd.concat([pd.read_csv(f+".csv.gz") for f in ["ferns","historical"]])
assert raw.key.is_unique and len(raw)==24339
in_bounds=raw[(raw.decimalLatitude<34)&(raw.decimalLongitude<132)]
assert set(in_bounds.key)==set(d.key) and len(d)==24320
s=pd.read_csv('site_metrics.csv')
assert not s.duplicated(['x','y']).any()
w=pd.read_csv('weather.csv')
assert (w.n<=w.attempts).all() and (w.avoided<=w.risk).all()
assert np.allclose(w.pred-w.obs,w.relief)
assert np.all(w.avoided-w.reverse==w.net_hours)
assert (w.loc[w.window==1,'net_hours']==w.loc[w.window==1,'net_run']).all()
e=pd.read_csv('events.csv.gz')
assert not e.duplicated(['site','day','h','cut','window']).any()
assert e.n.between(0,3).all() and e[e.n==0].pred.isna().all()
for key,q in e[e.n>0].groupby(['region','window']):
 a=q[q.cut==0]
 b=q[q.cut>0]
 assert set(zip(a.site,a.day,a.h))<=set(zip(b.site,b.day,b.h))
for f in ['fits.csv','results.csv']:
 a=pd.read_csv(f)
 assert a.auc0.between(0,1).all() and a.auc1.between(0,1).all()
 assert np.isfinite(a.gain).all()
print('PASS',len(d),'records',len(s),'sites',len(e),'window rows')
