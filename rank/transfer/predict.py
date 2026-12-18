import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
f=Path('locked.json').read_bytes()
assert hashlib.sha256(f).hexdigest()=='9a90b1bf5bd884bc23a91664b5f9507290cc5b8e83bee27cda01393d4e6bfe25'
lock=json.loads(f)
models=lock['models']
d=pd.read_csv('panel.csv.gz',dtype={'STATION':str},parse_dates=['slot'])
assert set(d.STATION).isdisjoint(lock['stations'])
assert not d.duplicated(['STATION','slot']).any()
d['date']=d.slot.dt.date
d['season']=np.cos((d.slot.dt.month-7)*np.pi/6)
d['h9']=(d.slot.dt.hour==9).astype(int)
d['h18']=(d.slot.dt.hour==18).astype(int)
d['root']=np.sqrt(d.mci.clip(lower=0))
for a in ['moist','dry','up','down']:
    for b in ['up','down','lift']:
        d[a+b]=d[a]*d[b]
for name,s in models.items():
    x=(d[s['cols']].to_numpy()-s['mean'])/s['scale']
    d[name]=expit(x@np.array(s['coef'])+s['intercept'])
d=d.dropna(subset=['fog',*models]).reset_index(drop=True)
assert np.isfinite(d[list(models)]).all().all()
assert len(d)==19039
assert hashlib.sha256(Path('ridge.json').read_bytes()).hexdigest()=='126c6bf9e9eeaee16d00e38dee3bf2f7d8391498398e0b7a1ec80d068d6d0779'
params=json.load(open('ridge.json'))
keys=['STATION','year']
r=pd.read_csv('dense.csv.gz',dtype={'STATION':str})
assert not r.duplicated(keys+['month','hour']).any()
r=r[r.hour.isin([9,12,18])&r.n.gt(0)].copy()
r['rate']=r.fog/r.n
a=r.pivot(index=keys,columns=['month','hour'],values='rate').dropna()
assert a.shape[1]==36
ref=a@np.array([2 if h==12 else 1 for m,h in a.columns])/48
g=d.groupby(keys)
s=g[['mci','rh','lcl','speed','nd2','lift','up','H','mask3','humidity','h_pair']].mean()
s=s.join(g.region.first()).join(g.size().rename('samples')).join(ref.rename('observed'),how='inner').join(r.groupby(keys).n.sum().rename('known')).reset_index()
s=s[s.groupby('STATION').year.transform('size')==2].copy()
for k,p in params.items():
 X=(s[p['cols']].values-p['mean'])/p['scale']
 assert np.isfinite(X).all()
 s[k+'_log']=X.clip(-4,4)@np.array(p['beta'])+p['bias']
 s[k]=(np.exp(s[k+'_log'])*p['smear']-.001).clip(0,1)
s.to_csv('external.csv',index=False)
print(s.groupby('region').agg({'STATION':'nunique','samples':'sum','known':'sum'}))
