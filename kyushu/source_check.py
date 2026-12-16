# Compare focal with other fern records collected by the same provider
# in the same half-degree box, year band and elevation stratum.
import pandas as pd,numpy as np
d=pd.read_csv('points.csv.gz').query("region=='Kyushu' and quality!='coarse'").copy()
p=pd.read_csv('site_metrics.csv')
v=d.merge(p,on=['x','y','region'])
e=pd.read_csv('events.csv.gz')
res=[]
def check(q,label,cols):
 q=q.copy()
 q['gx']=np.floor(q.x*2);q['gy']=np.floor(q.y*2);q['elev']=np.floor(q.z/200)
 for k in cols:
  b=q.groupby(['datasetKey','period','gx','gy','elev','unit']).agg(y=('target','max'),x=(k,'mean')).reset_index()
  r=b.groupby(['datasetKey','period','gx','gy','elev'])
  b=b[r.y.transform('nunique')==2]
  ix=b.groupby(['datasetKey','period','gx','gy','elev']).indices
  if len(b)==0:continue
  x=b.x.values;y=b.y.values
  values=[];sims=np.zeros(9999);rng=np.random.default_rng(89)
  for j in ix.values():
   u=x[j];w=y[j]/y[j].sum()-(1-y[j])/(1-y[j]).sum()
   values.append(u@w)
   sims+=rng.permuted(np.broadcast_to(u,(9999,len(j))),axis=1)@w
  res.append([label,k,len(ix),b.datasetKey.nunique(),len(y),sum(y),np.mean(values),(1+(np.abs(sims)>=abs(sum(values))-1e-12).sum())/10000])
check(d[d.valid],'MCI',['annual','day','night','july'])
check(v,'weather',['ambient','cloud'])
for (cut,w),u in e[e.n>0].groupby(['cut','window']):
 check(v.merge(u.groupby('site').mean(numeric_only=True).reset_index(),on='site'),f'cut{cut}_w{w}',['relief','hours30','load30','hours50','load50']+(['run30','run50'] if w==3 else []))
r=pd.DataFrame(res,columns='scenario feature strata sources units cases mean_diff p_two'.split())
from scipy.stats import false_discovery_control
r['BH']=false_discovery_control(r.p_two)
r.to_csv('source_check.csv',index=False)
print(r)
