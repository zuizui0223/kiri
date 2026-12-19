import pandas as pd,numpy as np,os
from scipy.stats import spearmanr
os.makedirs('out',exist_ok=True)
d=pd.read_csv('results/dense_sites.csv',dtype={'key':str}).set_index('key')

us=d.source.eq('OurAirports')
for k in [us,~us]:
 t=d[k]
 print('AUDIT',len(t),t.source.value_counts().to_dict(),(t.original-t.z).abs().median(),(t.h-t.z).abs().median(),t.edges.sum(),t.dates.sum())
print('ERR',d.assign(err=abs(d.z-d.h)).groupby('area').agg({'err':['median','max'],'months':'median','edges':'median'}))
records=[]
for limit in [100,50,150]:
 a=d[(d.source!='ISD')&(abs(d.h-d.z)<=limit)&(d.months>=8)&(d.dates>=12)].copy()
 a=a[a.groupby('area').z.transform('size')>=3]
 a['alt']=a.z/1000
 for area,g in a.groupby('area'):
  external=g.source.iloc[0]=='OurAirports'
  train=a[(a.area!=area)&(a.source!='OurAirports')]
  if train.area.nunique()<2:continue
  for model,cols in [('relative_only',['relative']),('with_boundary',['relative','edge']),('rel',['alt','relative']),('edge',['alt','edge']),('plus',['alt','relative','edge']),('static',['alt','relative','static']),('dynamic',['alt','relative','weighted'])]:
   def center(b):
    x=b[cols+['fog']]
    return (x-x.groupby(b.area).transform('mean')).values
   X=center(train)
   B=center(g)
   # Fixed ridge, centered within ranges. No test outcomes in fitting.
   scale=np.maximum(X[:,:-1].std(0),1e-6)
   x=X[:,:-1]/scale
   coef=np.linalg.solve(x.T@x+np.eye(len(cols)),x.T@X[:,-1])
   pred=B[:,:-1]/scale@coef
   y=B[:,-1]
   i,j=np.triu_indices(len(y),1)
   v=(pred[i]-pred[j])*(y[i]-y[j])
   ok=y[i]!=y[j]
   records.append([limit,'US' if external else 'EU',area,len(g),model,100*np.std(pred-y),spearmanr(y,pred).statistic,np.sum(v>0)+.5*np.sum((v==0)&ok),ok.sum()])
r=pd.DataFrame(records,columns='limit panel area n model rmse rho wins pairs'.split())
print('METRICS')
print(r.to_csv(index=False,float_format='%.7f'))
print('END-METRICS')
print(r.groupby(['limit','panel','model']).agg({'area':'size','n':'sum','rmse':'mean','rho':'mean','wins':'sum','pairs':'sum'}).to_string())
r.to_csv('out/scores.csv',index=False)
assert (r.panel=='US').any()

pd.testing.assert_frame_equal(pd.read_csv('results/dense_scores.csv'),r,rtol=1e-6,atol=1e-6)
print('Verified scores')
