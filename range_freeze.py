import pandas as pd,numpy as np,os
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
os.makedirs('out',exist_ok=True)

d=pd.concat([pd.read_csv('input/jp'+k+'.csv.gz').assign(year=k) for k in ['24']],ignore_index=True)
assert not d.duplicated(['station','utc']).any()
h=pd.read_csv('terrain/paths.csv')
d['lcc2']=d.lcc**2
d['dew']=np.log1p(d.dep.clip(0,30))
d['interaction']=d.lcc*d.dew
d['dew2']=d.dew**2
cols=['dew','dew2','lcc','lcc2','interaction']

import json
d['flux']=np.log1p(d.supply)
d['wind']=np.log1p(d.speed)
d['wetflux']=d.flux*d.humid
cols+=['flux','wind','wetflux']
names=['net','climb','ridge']
h=h.groupby('station')[names].mean()
for k in names:
 d[k]=np.arcsinh(d.station.map(h[k])/50)
 d[k+'wet']=d[k]*d.humid
 d[k+'flux']=d[k]*d.flux
 cols.extend([k,k+'wet',k+'flux'])
assert d[cols].notna().all().all()
for period,b in d.groupby('period'):
 X=b[cols].values
 scaler=StandardScaler().fit(X)
 model=LogisticRegression(C=1,max_iter=500).fit(scaler.transform(X),b.fog)
 beta=model.coef_[0]/scaler.scale_
 bias=model.intercept_[0]-beta@scaler.mean_
 env=X[:,:8]@beta[:8]+bias
 slopes=np.column_stack([beta[j]+beta[j+1]*b.humid+beta[j+2]*b.flux for j in [8,11,14]])
 np.savez_compressed('out/'+period+'.npz',env=env,slopes=slopes)
 print(period,len(b),beta,bias)
h.to_csv('out/train.csv')
