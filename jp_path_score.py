import pandas as pd,numpy as np,os
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
os.makedirs('out',exist_ok=True)

d=pd.concat([pd.read_csv('input/jp'+k+'.csv.gz').assign(year=k) for k in ['24','25']],ignore_index=True)
assert not d.duplicated(['station','utc']).any()
h=pd.read_csv('terrain/paths.csv')
old=pd.read_csv('old/terrain.csv.gz')
d['angle30']=((d.angle+2)//5*5)%360
modes={}
for k in ['valley','marine','mountain']:
 d['wet_'+k]=d.humid&d[k]
d['lcc2']=d.lcc**2
d['dew']=np.log1p(d.dep.clip(0,30))
d['interaction']=d.lcc*d.dew
d['dew2']=d.dew**2
cols=['dew','dew2','lcc','lcc2','interaction']

modes['base']=cols
modes['prior']=cols+['mountain','wet_mountain']
modes['all3']=cols+['valley','marine','mountain','wet_valley','wet_marine','wet_mountain']
for name,v in [('mean90',d.station.map(old.groupby('station').rise.mean())),('turn90',old.set_index(['station','angle']).rise.reindex(pd.MultiIndex.from_arrays([d.station,(d.angle+90)%360])).to_numpy())]:
 d[name+'_flag']=(d.speed>=2)&(v>=30)
 d[name+'_wet']=d.humid&d[name+'_flag']
 modes[name]=cols+[name+'_flag',name+'_wet']
d['flux']=np.log1p(d.supply)
d['wind']=np.log1p(d.speed)
d['wetflux']=d.flux*d.humid
modes['weather']=cols+['flux','wind','wetflux']
for name,offset in [('actual',0),('turn',90),('mean',None)]:
 fs=[]
 for var in ['net','climb','ridge']:
  hp=h.set_index(['station','angle30'])[var]
  if offset is None:v=d.station.map(h.groupby('station')[var].mean()).to_numpy()
  else:v=hp.reindex(pd.MultiIndex.from_arrays([d.station,(d.angle30+offset)%360])).to_numpy()
  k=name+var
  d[k]=np.arcsinh(v/50)
  d[k+'wet']=d[k]*d.humid
  d[k+'flux']=d[k]*d.flux
  fs.extend([k,k+'wet',k+'flux'])
 modes[name]=modes['weather']+fs
 if name=='actual':modes['path']=cols+[k for k in fs if not k.endswith('flux')]
modes['elevation']=cols+['z']
modes['noSupply']=modes['path']+['wind']
td=d.Td-273.15
e=611.2*np.exp(17.67*td/(td+243.5))
d['near']=np.log1p(622*e/(d.ps-.378*e)*d.speed)
d['wetnear']=d.near*d.humid
for var in ['net','climb','ridge']:
 d['actual'+var+'near']=d['actual'+var]*d.near
modes['local']=[f.replace('flux','near') for f in modes['actual']]
modes['actualElev']=modes['actual']+['z']
modes['meanElev']=modes['mean']+['z']
modes['priorElev']=modes['prior']+['z']
assert d[list(set(sum(modes.values(),[])))].notna().all().all()
for period,b in d.groupby('period'):
 for area,g in b.groupby('region'):
  train=b[(b.region!=area)&(b.year=="24")]
  for k,features in modes.items():
   model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
   model.fit(train[features],train.fog)
   d.loc[g.index,k]=model.predict_proba(g[features])[:,1]

d.to_csv('out/predictions.csv.gz',index=False)
rows=[]
for (year,period,area),g in d[d.region!='Hokkaido'].groupby(['year','period','region']):
 q=g.groupby('station')[['fog']+list(modes)].mean()
 q=q[(g.groupby('station').size()>=(200 if year=='24' else 130))&(g.groupby('station').month.nunique()>=(10 if year=='24' else 7))]
 for k in modes:
  rows.append([year,period,area,k,len(q),spearmanr(q.fog,q[k]).statistic,100*np.std(q.fog-q[k]),ap(g.fog,g[k])])
s=pd.DataFrame(rows,columns='year period region model n rho rmse AP'.split())
print('SCORES')
print(s.to_csv(index=False,float_format='%.8f'))
print('END')
s.to_csv('out/scores.csv',index=False)
for (yr,p),g in s.groupby(['year','period']):
 print(yr,p,g.groupby('model')[['rho','rmse','AP']].mean().round(5).to_string())
 for k,b in [('prior','mean90'),('prior','turn90'),('actual','mean'),('actual','turn'),('actual','prior'),('actual','all3'),('actual','path'),('actual','local'),('actual','noSupply'),('actualElev','meanElev'),('priorElev','elevation')]:
  x=g[g.model==k].set_index('region');y=g[g.model==b].set_index('region')
  diff=x.rho-y.rho
  print('DIFF',yr,p,k,b,round(diff.mean(),4),sum(diff>0),sum((diff>0)&(x.rmse<y.rmse)),np.quantile(np.random.default_rng(123).choice(diff.values,(10000,len(diff))).mean(1),[.025,.975]))
