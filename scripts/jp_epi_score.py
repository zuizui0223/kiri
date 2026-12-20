"""Predict annual reported fog fraction at untrained stations in withheld regions."""
import numpy as np,pandas as pd,json
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
d=pd.read_csv(next(Path('obs').rglob('annual24.csv.gz')))
assert not d.duplicated(['station','utc']).any()
d['night']=(d.period=='night').astype(float)
base=['dep','lcc','humid','formation','z','night']
g=d.groupby('station')
q=g[base+['fog']].mean().assign(region=g.region.first(),n=g.size(),months=g.month.nunique())
q=q[(q.n>=200)&(q.months>=10)].copy()
assert q[base].notna().all().all()
print('STATIONS',len(q),q.groupby('region').size().to_dict())
c=pd.read_csv('audit/counts.csv',dtype={'label':str})
results=[]
for (label,radius),a in c.groupby(['label','radius']):
 x=a.pivot(index='station',columns='group',values='cells').loc[q.index]
 print('SUPPORT',label,radius,*list((x>0).sum()),int((x[[0,1,2]]>0).all(axis=1).sum()),int((x[[0,3,2]]>0).all(axis=1).sum()))
 b=np.log1p(x).add_prefix('c')
 t=q.join(b)
 # proxy controls include Parmelia, Hypnum and Dryopteris
 adj=base+['c4','c5','c6']
 models=dict(weather=base,control=adj,three=adj+['c0','c1','c2'],wide=adj+['c0','c3','c2'],fern=adj+['c2'],lichen=adj+['c0'],moss=adj+['c1'])
 for region,v in t.groupby('region'):
    u=t[t.region!=region]
    for mode,cols in models.items():
        # prevent unseen positive features from affecting prediction
        cols=[k for k in cols if u[k].nunique()>1]
        model=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(u[cols],u.fog)
        y=v.fog.to_numpy()
        pred=np.clip(model.predict(v[cols]),0,1)
        rho=spearmanr(y,pred).statistic if len(y)>=4 and np.ptp(y)>0 and np.ptp(pred)>0 else np.nan
        results.append([label,radius,region,mode,len(v),100*np.sqrt(np.mean((y-pred)**2)),rho])
s=pd.DataFrame(results,columns='label radius region model n rmse_pp rho'.split())
s.to_csv('audit/folds.csv',index=False)
for (label,radius),a in s.groupby(['label','radius']):
 m=a.groupby('model')[['rmse_pp','rho']].mean()
 print('MEAN',label,radius,m.round(6).T.to_json())
 if radius==25:
    print('FOLDS',label,a.round(6).to_json(orient='values'))
