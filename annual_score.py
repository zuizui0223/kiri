import pandas as pd,numpy as np,os
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
os.makedirs('out',exist_ok=True)
import sys
year=sys.argv[1]
d=pd.concat([pd.read_csv('out/annual'+k+'.csv.gz').assign(year=k) for k in (['24'] if year=='24' else ['24','25'])],ignore_index=True)
assert not d.duplicated(['station','utc']).any() and d.groupby('station').region.nunique().max()==1
for k in ['valley','marine','mountain']:
 d['wet_'+k]=d.humid&d[k]
d['lcc2']=d.lcc**2
d['dew']=np.log1p(d.dep.clip(0,30))
d['interaction']=d.lcc*d.dew
d['dew2']=d.dew**2
cols=['dew','dew2','lcc','lcc2','interaction']
modes={'base':cols,'plus':cols+['valley','marine','mountain','wet_valley','wet_marine','wet_mountain']}
for period,b in d.groupby('period'):
 for area,g in b.groupby('region'):
  train=b[(b.region!=area)&(b.year=="24")]
  for k,features in modes.items():
   model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
   model.fit(train[features],train.fog)
   d.loc[g.index,k]=model.predict_proba(g[features])[:,1]
d=d[d.year==year].copy()
print('stations',d.station.nunique(),d.date.min(),d.date.max(),d.date.nunique())
d.to_csv('out/oof'+year+'.csv.gz',index=False)
metrics=[];sites=[]
def evaluate(region,period,g,strict=False):
 models=['humid','formation','base','plus']
 q=g.groupby('station')[['fog']+models].mean()
 q['n']=g.groupby('station').size()
 q['months']=g.groupby('station').month.nunique()
 q=q[(q.n>=(200 if year=='24' else 130))&(q.months>=(10 if year=='24' else 7))]
 if not strict:sites.append(q.assign(region=region,period=period).reset_index())
 for k in models:
  rho=spearmanr(q.fog,q[k]).statistic if len(q)>=3 and min(q.fog.nunique(),q[k].nunique())>1 else np.nan
  i,j=np.triu_indices(len(q),1)
  z=q.fog.values;v=q[k].values.astype(float)
  win=(z[i]-z[j])*(v[i]-v[j]);win=win[z[i]!=z[j]]
  y=g.fog.values;pred=g[k].values.astype(float)
  ba=tp=fp=np.nan
  if k in ('humid','formation'):
   tp=(pred*y).sum();fp=pred.sum()-tp
   if y.sum():ba=(tp/y.sum()+1-fp/(len(y)-y.sum()))/2
  metrics.append([region,period,k,len(g),int(y.sum()),tp,fp,ba,ap(y,pred) if y.sum() else np.nan,len(q),rho,len(win),sum(win>0)+.5*sum(win==0),100*(q.fog-q[k]).std(ddof=0)])
for (region,period),g in d.groupby(['region','period']):
 evaluate(region,period,g)
for region,g in d.groupby('region'):evaluate(region,'annual',g)
d=d[d.region!='Hokkaido']
for p,g in d.groupby('period'):
 evaluate('External',p,g)
 print('CONDITIONS',p,g[['wet_valley','wet_marine','wet_mountain']].sum().tolist(),g[g.fog==1][['wet_valley','wet_marine','wet_mountain']].sum().tolist())
evaluate('External','annual',d)
s=pd.DataFrame(metrics,columns='region period model n positives tp fp BA AP stations rho pairs wins rmse'.split())
pd.concat(sites).to_csv('out/stations'+year+'.csv',index=False)
s.to_csv('out/metrics'+year+'.csv',index=False)
print('SCORES'+year)
print(s.to_csv(index=False,float_format='%.7f'))
print('ENDSCORES')

for period in ['day','night','annual']:
 a=s[(s.period==period)&~s.region.isin(['External','Hokkaido'])]
 for k,l in [('base','plus'),('humid','formation')]:
  b=a[a.model==k].set_index('region');e=a[a.model==l].set_index('region')
  for field in (['AP','rho'] if k=='base' else ['BA','rho']):
   diff=(e[field]-b[field]).dropna()
   if not len(diff):continue
   r=np.random.default_rng(2025).choice(diff.to_numpy(),size=(10000,len(diff))).mean(1)
   print('DELTA',period,k,field,len(diff),round(b.loc[diff.index,field].mean(),5),round(e.loc[diff.index,field].mean(),5),int((diff>0).sum()),np.quantile(r,[.025,.975]))
# Day/night station sampling sensitivity, compare one local hour at a time
for hour,g in d.groupby('hour'):
 vals=[]
 for area,b in g.groupby('region'):
  q=b.groupby('station')[['fog','base','plus']].mean()
  q=q[(b.groupby('station').month.nunique()>=(10 if year=='24' else 7))&(b.groupby('station').size()>=(200 if year=='24' else 130))]
  if len(q)>=3 and q.fog.nunique()>1:
   vals.append([spearmanr(q.fog,q[k]).statistic for k in ['base','plus']])
 if vals:print('SINGLE',hour,len(vals),np.mean(vals,axis=0))
