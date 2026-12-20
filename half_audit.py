import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from itertools import product
Path('audit').mkdir(exist_ok=True)
m=pd.read_csv('baseline.csv').set_index('station')
results=[];preds=[]
def fit(a,b,y):
 k=a.columns[a.std()>1e-8]
 if not len(k):return np.full(len(b),y.mean())
 return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(a[k],y).predict(b[k])
for year in [24,0]:
 if year==24:d=pd.read_csv(next(Path('obs').rglob('annual24.csv.gz')))
 else:
    m=pd.read_csv('sites/sites.csv').set_index('station')
    d=pd.read_csv('out/us.csv.gz').assign(region='external')
 assert not d.duplicated(['station','utc']).any()
 d['night']=(d.period=='night').astype(float)
 d['lift']=np.arcsinh(d.rise/50)*d.humid*d.speed.clip(0,10)
 g=d.groupby('station')
 loc=['z','bowl','lift','dep','lcc','formation','night']
 q=g[loc+['fog','lat','lon']].mean().assign(region=g.region.first(),n=g.size(),months=g.month.nunique()).join(m[['cif_annual','below_lowest_level_share']]).rename(columns={'cif_annual':'M'})
 q=q[(q.n>=200)&(q.months>=10)].dropna()
 print('SITES',year,len(q),q.region.value_counts().to_dict(),q.below_lowest_level_share.median(),sum(q.below_lowest_level_share==0),sum(q.z>=200))


 if year==24:u=q.copy()
assert len(u)==95 and not len(q.index.intersection(u.index))
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.metrics.pairwise import haversine_distances
from scipy.spatial.distance import squareform
q=q.sort_index()
km=6371*haversine_distances(np.radians(q[['lat','lon']]))
print('TOTAL',len(q),len(u),m.loc[q.index].nearest.min())
assert m.loc[q.index].nearest.min()>10
for width in [200,100,300]:
 q['region']=fcluster(linkage(squareform(km,checks=False),method='complete'),width,criterion='distance')
 for reg,v in q.groupby('region'):
    if len(v)<3:continue
    cal=np.clip(fit(u[['M']],v[['M']],u.fog),0,1)
    target=cal.mean()
    x=u[loc]-u.groupby('region')[loc].transform('mean')
    test=v[loc]-v[loc].mean()
    y=u.fog-u.groupby('region').fog.transform('mean')
    score=fit(x,test,y)
    rank=np.empty_like(cal)
    rank[np.argsort(score,kind='stable')]=np.sort(cal)
    assert np.allclose(np.sort(rank),np.sort(cal))

    half=(cal+rank)/2
    assert abs(half.mean()-target)<1e-12
    for name,p in [('cal',cal),('half',half)]:
        e=100*(p-v.fog.values)
        rho=spearmanr(p,v.fog).statistic if np.ptp(p)>0 and v.fog.nunique()>1 else np.nan
        results.append([width,reg,len(v),name,np.sqrt(np.mean(e**2)),e.std(),rho])
        preds.extend([[width,reg,st,name,a,b] for st,a,b in zip(v.index,v.fog,p)])
s=pd.DataFrame(results,columns='width region n model rmse centered rho'.split())
s.to_csv('out/scores.csv',index=False)
pd.DataFrame(preds,columns='width region station model obs pred'.split()).to_csv('out/pred.csv',index=False)
for width,h in s.groupby('width'):
 print('RESULT',width,h.n.sum()//2,h.region.nunique(),h.groupby('model')[['rmse','centered','rho']].mean().round(7).to_json(orient='index'))
 print('ROWS',h.round(7).to_json(orient='values'))
 for col in ['rmse','centered','rho']:
    a=h.pivot(index='region',columns='model',values=col).dropna()
    d=((a.half-a.cal)*(1 if col=='rho' else -1)).values
    if len(d):
        b=np.random.default_rng(118).choice(d,(10000,len(d))).mean(axis=1)
        print('GAIN',width,col,len(d),sum(d>0),d.mean(),*np.quantile(b,[.025,.975]))
if 200 not in s.width.values:print('INELIGIBLE: no three-station cluster at 200 km')
print('PANEL',q[['lat','lon','n','z']].round(3).to_json(orient='index'))
