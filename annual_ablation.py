import pandas as pd,numpy as np,os
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
os.makedirs('out',exist_ok=True)
import sys
year='25'
d=pd.concat([pd.read_csv('input/annual'+k+'.csv.gz').assign(year=k) for k in (['24'] if year=='24' else ['24','25'])],ignore_index=True)
assert not d.duplicated(['station','utc']).any() and d.groupby('station').region.nunique().max()==1
for k in ['valley','marine','mountain']:
 d['wet_'+k]=d.humid&d[k]
d['lcc2']=d.lcc**2
d['dew']=np.log1p(d.dep.clip(0,30))
d['interaction']=d.lcc*d.dew
d['dew2']=d.dew**2
cols=['dew','dew2','lcc','lcc2','interaction']
modes={'base':cols,'plus':cols+['valley','marine','mountain','wet_valley','wet_marine','wet_mountain']}

for k in ['valley','marine','mountain']:
 modes["add_"+k]=cols+[k,'wet_'+k]

for period,b in d.groupby('period'):
 for area,g in b.groupby('region'):
  train=b[(b.region!=area)&(b.year=="24")]
  for k,features in modes.items():
   model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
   model.fit(train[features],train.fog)
   d.loc[g.index,k]=model.predict_proba(g[features])[:,1]

d=d[d.region!='Hokkaido']
rows=[]
for (yr,p),g in d.groupby(['year','period']):
 print('FLAGS',yr,p,g[['valley','wet_valley']].sum().tolist())
 for region,b in g.groupby('region'):
  q=b.groupby('station')[['fog']+list(modes)].mean()
  q=q[(b.groupby('station').size()>=(200 if yr=='24' else 130))&(b.groupby('station').month.nunique()>=(10 if yr=='24' else 7))]
  for k in modes:
   rows.append([yr,p,region,k,len(q),spearmanr(q.fog,q[k]).statistic,ap(b.fog,b[k])])
s=pd.DataFrame(rows,columns='year period region model n rho AP'.split())
print(s.groupby(['year','period','model'])[['rho','AP']].mean().to_string())
print('DETAIL')
print(s.to_csv(index=False,float_format='%.7f'))
print('ENDDETAIL')
s.to_csv('out/ablation.csv',index=False)
