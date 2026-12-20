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
from scipy.spatial.distance import squareform
x=u[loc]-u.groupby('region')[loc].transform('mean')
y=u.fog-u.groupby('region').fog.transform('mean')
q['cal']=np.clip(fit(u[['M']],q[['M']],u.fog),0,1)
q['score']=fit(x,q[loc]-q[loc].mean(),y)
q['events']=(q.n*q.fog).round().astype(int)
s=pd.read_csv('out/pred.csv')
for width in [200,300]:
 v=s[s.width==width].pivot(index=['region','station'],columns='model',values='pred').reset_index().set_index('station')
 assert np.allclose(v.cal,q.loc[v.index,'cal'])
 v=v.join(q[['n','events','fog','z','below_lowest_level_share']])
 print('DETAIL',width,v.reset_index().to_csv(index=False).replace('\n','|'))
for high in [0,500]:
 a=[]
 for i,j in zip(*np.where(np.triu(km<=200,1))):
    v=q.iloc[[i,j]]
    if v.z.min()<high:continue
    yy=v.fog.values
    cc=v.cal.values
    rr=np.empty_like(cc)
    rr[np.argsort(v.score.values)]=np.sort(cc)
    hh=(cc+rr)/2
    a.append([*v.index,km[i,j],np.ptp(yy),*(100*np.std(yy-p) for p in [cc,hh]),*(np.sign(np.diff(yy)[0]*np.diff(p)[0]) for p in [cc,hh])])
 if a:
    f=pd.DataFrame(a,columns='left right km gap cal half old new'.split())
    print('PAIRS',high,len(f),len(set(f.left)|set(f.right)),f.cal.mean(),f.half.mean(),(f.half<f.cal-1e-10).sum(),(f.half>f.cal+1e-10).sum())
    f.to_csv('out/pair'+str(high)+'.csv',index=False)
