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
def project(p,target):
 lo,hi=-2.,2.
 for _ in range(70):
    mid=(lo+hi)/2
    if np.clip(p+mid,0,1).mean()<target:lo=mid
    else:hi=mid
 return np.clip(p+mid,0,1)
for year in [24,25]:
 d=pd.read_csv(next(Path('obs').rglob(f'annual{year}.csv.gz')))
 assert not d.duplicated(['station','utc']).any()
 d['night']=(d.period=='night').astype(float)
 d['lift']=np.arcsinh(d.rise/50)*d.humid*d.speed.clip(0,10)
 g=d.groupby('station')
 loc=['z','bowl','lift','dep','lcc','formation','night']
 q=g[loc+['fog','lat','lon']].mean().assign(region=g.region.first(),n=g.size(),months=g.month.nunique()).join(m[['cif_annual','below_lowest_level_share']]).rename(columns={'cif_annual':'M'})
 q=q[(q.n>=(200 if year==24 else 130))&(q.months>=(10 if year==24 else 7))].dropna()
 print('SITES',year,len(q),q.region.value_counts().to_dict(),q.below_lowest_level_share.median(),sum(q.below_lowest_level_share==0),sum(q.z>=200))

 if year==24:train=q.copy()
 else:
    q=q.loc[q.index.intersection(train.index)]
    assert (q.region==train.loc[q.index].region).all()
 for reg,v in q.groupby('region'):
    dist=111.2*np.hypot((train.lon.values[:,None]-v.lon.values)*np.cos(np.radians(v.lat.values)),train.lat.values[:,None]-v.lat.values)
    u=train[(train.region!=reg)&(dist.min(axis=1)>50)]
    cal=np.clip(fit(u[['M']],v[['M']],u.fog),0,1)
    target=cal.mean()
    x=u[loc]-u.groupby('region')[loc].transform('mean')
    test=v[loc]-v[loc].mean()
    y=u.fog-u.groupby('region').fog.transform('mean')
    score=fit(x,test,y)
    rank=np.empty_like(cal)
    rank[np.argsort(score,kind='stable')]=np.sort(cal)
    assert np.allclose(np.sort(rank),np.sort(cal))
    res=u.fog-fit(u[['M']],u[['M']],u.fog)
    adj=fit(x,test,res-res.groupby(u.region).transform('mean'))
    models=dict(raw=v.M.values,cal=cal,rank=rank,half=(rank+cal)/2,local=project(score,target),residual=project(cal+adj,target))
    for name,p in models.items():
        delta=abs(p.mean()-target)
        if name!='raw':assert delta<1e-12
        err=(p-v.fog.values)*100
        rho=spearmanr(p,v.fog).statistic
        results.append([year,reg,len(u),len(v),name,np.sqrt(np.mean(err**2)),err.std(),rho,delta])
        preds.extend([[year,reg,s,name,o,b] for s,o,b in zip(v.index,v.fog,p)])
s=pd.DataFrame(results,columns='year region train test model rmse centered rho drift'.split())
s.to_csv('audit/regions.csv',index=False)
pd.DataFrame(preds,columns='year region station model obs pred'.split()).to_csv('audit/pred.csv',index=False)
print('DRIFT',s[s.model!='raw'].drift.max())
for year,h in s.groupby('year'):
 print('MEAN',year,h.groupby('model')[['rmse','centered','rho']].mean().round(6).to_json(orient='index'))
 print('ROWS',h.round(8).to_json(orient='values'))
 for col in ['rmse','centered','rho']:
    a=h.pivot(index='region',columns='model',values=col)
    for k in ['rank','half','local','residual']:
        d=((a[k]-a.cal)*(1 if col=='rho' else -1)).dropna().values
        b=np.random.default_rng(118).choice(d,(10000,len(d))).mean(axis=1)
        print('GAIN',year,col,k,len(d),sum(d>0),d.mean(),*np.quantile(b,[.025,.975]))
