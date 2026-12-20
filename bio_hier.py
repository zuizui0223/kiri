import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from itertools import product
c=pd.read_csv('audit/counts.csv',dtype={'label':str})
m=pd.read_csv('baseline.csv').set_index('station')
results=[];preds=[]
def fit(a,b,y):
 k=a.columns[a.std()>1e-8]
 if not len(k):return np.full(len(b),y.mean())
 return make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(a[k],y).predict(b[k])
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
 for label,r,buffer in [('legacy',25,50),('legacy',10,50),('1000',25,50),('legacy',25,0)]:
    a=c[(c.label==label)&(c.radius==r)].pivot(index='station',columns='group',values='cells')
    t=q.loc[q.index.intersection(a.index)].join(np.log1p(a).add_prefix('b'))
    ctrl=['b4','b5','b6'];bio=['b0','b3','b2']
    for reg,v in t.groupby('region'):
        dist=111.2*np.hypot((t.lon.values[:,None]-v.lon.values)*np.cos(np.radians(v.lat.values)),t.lat.values[:,None]-v.lat.values)
        u=t[(t.region!=reg)&(dist.min(axis=1)>buffer)]
        z={'MCI':v.M.values,'cal':fit(u[['M']],v[['M']],u.fog)}
        for mode,features in [('physical',[]),('control',ctrl),('full',ctrl+bio),('bio',bio)]:
            cols=['M']+features
            # fitted broad-scale prediction, then within-region residual regression
            p=fit(u[cols],u[cols],u.fog)
            b=fit(u[cols],v[cols],u.fog)
            resid=u.fog-p
            y=resid-resid.groupby(u.region).transform('mean')
            x=u[loc]-u.groupby('region')[loc].transform('mean')
            local=fit(x,v[loc]-v[loc].mean(),y)
            z[mode]=b+local-local.mean()
            if mode=='full':z['broad']=b
        for name,p in z.items():
            p=np.clip(p,0,1)
            err=(p-v.fog.values)*100
            rho=spearmanr(p,v.fog).statistic if np.ptp(p)>0 and v.fog.nunique()>1 else np.nan
            results.append([year,label,r,buffer,reg,len(u),len(v),name,np.sqrt(np.mean(err**2)),err.std(),rho])
            preds.extend([[year,label,r,buffer,reg,st,name,obs,pr] for st,obs,pr in zip(v.index,v.fog,p)])
s=pd.DataFrame(results,columns='year label radius buffer region train test model rmse centered rho'.split())
s.to_csv('audit/regions.csv',index=False)
pd.DataFrame(preds,columns='year label radius buffer region station model obs pred'.split()).to_csv('audit/pred.csv',index=False)
for key,h in s.groupby(['year','label','radius','buffer']):
 print('MET',*key,h.groupby('model')[['rmse','centered','rho']].mean().round(6).to_json(orient='index'))
 if key==(24,'legacy',25,50):
    print('MAIN',h.round(7).to_json(orient='values'))
    for col in ['rmse','centered','rho']:
        a=h.pivot(index='region',columns='model',values=col)
        for k in ['MCI','cal','physical','control']:
            diff=((a.full-a[k])*(1 if col=='rho' else -1)).dropna().values
            boot=np.random.default_rng(212).choice(diff,(10000,len(diff))).mean(axis=1)
            print('GAIN',col,k,len(diff),sum(diff>0),diff.mean(),*np.quantile(boot,[.025,.975]))
