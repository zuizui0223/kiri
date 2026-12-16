import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
r=pd.read_csv('community/evaluation.csv')
m=pd.read_csv('community/matched.csv')
w=pd.read_csv('community/weights.csv')
assert len(r)==70 and not r.duplicated(['scenario','region','metric']).any()
assert m.q_primary.notna().sum()==10 and (m.q_primary.dropna()>.05).all()
assert r.auc.between(0,1).all() and m.p.between(0,1).all()
assert 'Hymenophyllaceae' not in w.family.unique()
for area,q in d.groupby('region'):
 x=q[(q.target==0)&q.species.notna()]
 f=q[q.target==1]
 u=set(x.unit)
 a=r[(r.scenario=='primary')&(r.region==area)]
 assert (a.n==len(u)).all() and (a.cases==len(u&set(f.unit))).all()
 print(area,len(u),len(u&set(f.unit)),x.species.nunique())
 if area=='Kyushu':
  assert set(x.species)==set(w.loc[w.metric=='moist','species'])
  mainland=set(x.species)
 else:
  print('island taxa shared',len(set(x.species)&mainland),'of',x.species.nunique())
  print('island grids without mainland species',len(u-set(x[x.species.isin(mainland)].unit)))
assert pd.read_csv('site_metrics.csv').shape[0]==5997
print('PASS')
