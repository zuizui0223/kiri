from pathlib import Path
import pandas as pd,numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
out=Path('dense_out');out.mkdir(exist_ok=True)
sites=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str})
def load(year):
 b=sites[sites.year==year].reset_index(drop=True).copy()
 t=pd.date_range(str(year),str(year+1),freq='h',inclusive='left',tz='UTC')
 c=pd.read_csv(f'source/calendar{year}.csv')
 assert (pd.to_datetime(c.time,utc=True)==t).all()
 start=1+(3*(12*year+t.month))%7
 c['old']=((t.day-start)%7==0)&(t.day-start<28)&((t.hour==12)|((t.day<=14)&t.hour.isin([9,18])))
 assert c.old.sum()==96
 o=pd.read_csv(f'source/obs{year}.csv.gz',index_col=0)
 assert (pd.to_datetime(o.index,utc=True)==t).all()
 y=o[b.STATION].values.T
 data=np.load(f'source/weather{year}.npz')
 X=np.stack([data[k] for k in b.STATION]).astype(float)
 assert np.isfinite(X).all()
 rh,cloud,wind,temp,dew=X.transpose(1,0,2)
 r=rh/100;l=cloud/100
 wet=np.exp(-np.maximum(temp-dew,0)/2)
 def static(k):return np.broadcast_to(b[k].values[:,None],r.shape)
 Z=np.stack([r,l,wind,temp,wet,l*wet,wet*np.exp(-wind/3),l*wind,static('z'),static('v3'),static('relief')],axis=-1)
 return b,t,c.old.values,y,Z
a,ta,oldA,ya,X=load(2023)
b,t,old,y,Z=load(2024)
assert not set(a.region)&set(b.region) and not set(a.STATION)&set(b.STATION)
mask=np.isfinite(ya)
fit=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,tol=1e-8))
fit.fit(X[mask],ya[mask])
prob=fit.predict_proba(Z.reshape(-1,Z.shape[-1]))[:,1].reshape(y.shape)
b['count24']=np.isfinite(y).sum(1)
b['rawAnnual']=np.nanmean(y,axis=1)
def balance(x):
 return np.nanmean([np.nanmean([np.nanmean(x[:,(t.month==m)&(t.hour==h)],axis=1) for h in range(24)],axis=0) for m in range(1,13)],axis=0)
b['annual']=balance(y)
b['cells']=np.sum([np.isfinite(y[:,(t.month==m)&(t.hour==h)]).any(axis=1) for m in range(1,13) for h in range(24)],axis=0)
b['legacy']=np.average(prob[:,old],axis=1)
b['matchedHours']=np.average([prob[:,t.hour==h].mean(1) for h in [9,12,18]],axis=0,weights=[1,2,1])
b['allHours']=prob.mean(1)
b['matchedReports']=np.nanmean(np.where(np.isfinite(y),prob,np.nan),axis=1)
print('observations',mask.sum(),b.count24.sum(),b.cells.describe(),flush=True)
# A common random hour in each equal-length time stratum at all stations.
def summarize(P,ref,subset):
 rows=[]
 for region,df in b[subset].groupby('region'):
  if len(df)<3:continue
  z=P[:,df.index];u=df[ref].values
  v=rankdata(z,axis=1);v-=v.mean(1,keepdims=True)
  w=rankdata(u);w-=w.mean()
  rho=(v@w)/np.sqrt((v*v).sum(1)*(w@w))
  i,j=np.triu_indices(len(u),1)
  pair=(np.sign((z[:,i]-z[:,j])*(u[i]-u[j]))[:,u[i]!=u[j]].mean(1)+1)/2
  e=100*(z-u)
  rows.append(pd.DataFrame(dict(region=region,n=len(u),rho=rho,pair=pair,MAE=abs(e).mean(1),localMAE=abs(e-e.mean(1,keepdims=True)).mean(1),samplingMAE=100*abs(z-df.allHours.values).mean(1),rep=np.arange(len(P)))))
 return pd.concat(rows,ignore_index=True)
rng=np.random.default_rng(20241219)
runs=[]
for name in ['legacy','matchedHours','allHours','matchedReports','linear',96,384,1464,2928,4392,"three96","three384"]:
 if isinstance(name,int):
  edges=np.arange(name+1)*len(t)//name
  idx=rng.integers(edges[:-1],edges[1:],size=(300,name))
  P=np.stack([prob[:,ix].mean(1) for ix in idx])
 elif name.startswith('three'):
  n=int(name[5:])//96
  P=0.
  for m0 in range(1,13):
   days=np.where((t.month==m0)&(t.hour==0))[0]
   selected=days[rng.random((300,len(days))).argsort(axis=1)[:,:4*n]]
   for hour,count,wt in [(9,2*n,1),(12,4*n,2),(18,2*n,1)]:
    P=P+wt*prob[:,selected[:,:count]+hour].mean(axis=2).T/48
 else:P=b[name].values[None,:]
 for ref,subset in [('annual',b.cells>0),('matched',b.cells>0),('complete',b.cells==288),('rawAnnual',b.cells>0)]:
  rr=summarize(P,ref if ref!='complete' else 'annual',subset)
  if name=='linear':rr[['MAE','localMAE','samplingMAE']]=np.nan
  rr['sample']=str(name);rr['target']=ref;runs.append(rr)
r=pd.concat(runs,ignore_index=True)
r.to_csv(out/'replicates.csv.gz',index=False)
b.to_csv(out/'sites.csv',index=False)
measures=['rho','pair','MAE','localMAE','samplingMAE']
regions=r.groupby(['target','sample','region'])[measures].mean().reset_index()
regions.to_csv(out/'regions.csv',index=False)
g=r.groupby(['target','sample','rep'])[measures].mean().reset_index()
s=g.groupby(['target','sample'])[measures].mean()
s['rho025']=g.groupby(['target','sample']).rho.quantile(.025)
s['rho975']=g.groupby(['target','sample']).rho.quantile(.975)
s.to_csv(out/'summary.csv');print(s.loc['annual'].round(4))
# Paired regional differences of schedule-average skill; fixed fitted model.
rows=[]
for target,u in regions.groupby('target'):
 for metric in ['rho','MAE','localMAE']:
  tab=u.pivot(index='region',columns='sample',values=metric)
  for base in ['legacy','96','384','1464','matchedHours']:
   diff=tab.allHours-tab[base]
   ci=np.quantile(rng.choice(diff,(10000,len(diff))).mean(1),[.025,.975])
   rows.append([target,metric,base,diff.mean(),*ci,(diff>0 if metric=='rho' else diff<0).sum()])
pd.DataFrame(rows,columns='target metric base delta lo hi improved'.split()).to_csv(out/'paired.csv',index=False)
