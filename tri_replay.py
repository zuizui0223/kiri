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
def summary(d,m):
 assert not d.duplicated(['station','utc']).any()
 d['night']=(d.period=='night').astype(float)
 d['lift']=np.arcsinh(d.rise/50)*d.humid*d.speed.clip(0,10)
 g=d.groupby('station')
 loc=['z','bowl','lift','dep','lcc','formation','night']
 q=g[loc+['fog','lat','lon']].mean().assign(region=g.region.first(),n=g.size(),months=g.month.nunique()).join(m[['cif_annual','below_lowest_level_share']]).rename(columns={'cif_annual':'M'})
 q=q[(q.n>=200)&(q.months>=10)].dropna()

 return q
u=summary(pd.read_csv(next(Path('obs').rglob('annual24.csv.gz'))),m)
assert len(u)==95
loc=['z','bowl','lift','dep','lcc','formation','night']
m=pd.read_csv('sites/sites.csv').set_index('station')
data=pd.read_csv('out/tri.csv.gz').assign(region='external')
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.metrics.pairwise import haversine_distances
from scipy.spatial.distance import squareform
for mode in ['coded','metar','visibility']:
 d=data.copy()
 if mode=='metar':d=d[d.met].copy()
 if mode=='visibility':d['fog']=(d.vis<1000).astype(float)
 d=d.dropna(subset=['fog']).sort_values(['met','gap'],ascending=[False,True]).drop_duplicates(['station','utc'])
 if d.empty:continue
 a=summary(d,m).join(m[['area','nearest','unused','relief']])
 a['events']=(a.n*a.fog).round().astype(int)
 assert not len(u.index.intersection(a.index))
 print('ELIGIBLE',mode,a.groupby(['area','unused']).size().to_dict())
 print("EXPOSURE",mode,a[['area','unused','n','events','z','below_lowest_level_share']].round(4).to_json(orient='index'))
 a.to_csv('out/'+mode+'.csv')
 for area in ['Alps','Taiwan','Andes']:
  for panel in ['unused','all']:
   q=a[(a.area==area)&(a.unused if panel=='unused' else a.n>0)].sort_index().copy()
   if len(q)<3:continue
   if panel=='unused':assert q.nearest.min()>10
   km=6371*haversine_distances(np.radians(q[['lat','lon']]))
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
           results.append([mode,area,panel,int(v.events.sum()),width,reg,len(v),name,np.sqrt(np.mean(e**2)),e.std(),rho])
           preds.extend([[mode,area,panel,width,reg,st,name,a,b] for st,a,b in zip(v.index,v.fog,p)])
   
s=pd.DataFrame(results,columns='mode area panel events width region n model rmse centered rho'.split())
s.to_csv('out/scores.csv',index=False)
pd.DataFrame(preds,columns='mode area panel width region station model obs pred'.split()).to_csv('out/pred.csv',index=False)
for key,h in s.groupby(['mode','area','panel','width']):
 print('RESULT',*key,h.n.sum()//2,h.region.nunique(),int(h.events.sum()/2),h.groupby('model')[['rmse','centered','rho']].mean().round(7).to_json(orient='index'))
 if key[3]==200:
    print('ROWS',h.round(8).to_json(orient='values'))
    if key[0]=='coded' and key[2]=='unused':
        print('STATIONS',key[1],pd.DataFrame(preds,columns='mode area panel width region station model obs pred'.split()).query("mode=='coded' and panel=='unused' and width==200 and model=='cal'").station.tolist())
    if key[0]=='coded':
        for col in ['centered','rho']:
            v=h.pivot(index='region',columns='model',values=col).dropna()
            z=((v.half-v.cal)*(1 if col=='rho' else -1)).to_numpy()
            if len(z)>=3:
                b=np.random.default_rng(118).choice(z,(10000,len(z))).mean(axis=1)
                print('CI',*key,col,len(z),sum(z>0),z.mean(),*np.quantile(b,[.025,.975]))
