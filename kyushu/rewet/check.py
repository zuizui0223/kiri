import pandas as pd,numpy as np
def read(f):return pd.read_csv('rewet/'+f+'.csv')
d=read('tests');m=d.query("scenario=='primary'")
assert len(m)==24 and m.q.notna().all() and d.auc.between(0,1).all()
assert not d.duplicated(['scenario','method','region','metric']).any()
assert set(zip(m.n,m.cases))=={(3875,582),(92,46)}
w=read('weather')
assert np.allclose(w.hits/w.onsets,w.fraction)
s=read('local_0.5_10')
assert len(s)==5997 and (s.return6<=s.return24).all() and s.wait.between(1,24).all()
for region,g in s.groupby('region'):
 r=w.query("region==@region and vpd==.5 and water==10").iloc[0]
 assert np.isclose((g.return24*g.onsets).sum(),r.hits)
 assert np.isclose(np.average(g.wait,weights=g.onsets),r.capped_wait)
assert len(read('timing'))==6
print('PASS',len(d),m.q.min())
