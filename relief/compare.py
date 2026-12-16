import json,numpy as np,pandas as pd
from vpd import longest
a=np.load('../vpd.npz')
t=pd.DatetimeIndex(a['utc'])
cf,lw,sub,vpd=[a[k] for k in ['cf','lw','sub','vpd']]
d=pd.read_csv('records.csv').drop_duplicates('cell')
assert np.array_equal(d.cell,a['cell'])
files=[np.load(f'ssrd/ssrd_{i}.npz') for i in range(12)]
assert all(json.loads(str(f['attrs']))['units']=='J m**-2' and np.array_equal(f['lat'],np.arange(23,24.01,.25)) and np.array_equal(f['lon'],np.arange(120,121.01,.25)) for f in files)
assert np.array_equal(t.values,np.concatenate([f['utc'] for f in files]))
solar=np.concatenate([f['ssrd'] for f in files])/3600.
print('solar range',solar.min(),solar.max())
assert np.isfinite(solar).all() and solar.min()>=-0.1 and solar.max()<1500
solar=np.maximum(0,solar)
r,c=np.array([list(map(int,v.split('_')[1:])) for v in d.cell]).T
x=(c+.5)/300;y=4-(r+.5)/300
i=x.astype(int);j=y.astype(int);u=x-i;v=y-j
sw=solar[:,j,i]*(1-u)*(1-v)+solar[:,j+1,i]*(1-u)*v+solar[:,j,i+1]*u*(1-v)+solar[:,j+1,i+1]*u*v
# 10:00-17:00 Taiwan, t-2 and t-1 are in the same daytime window.
def unfold(x):
 return x.reshape(92,24,-1)
v,c,s=map(unfold,[vpd,cf,sw])
out=[];aud=[]
for h in range(2,10):
 for kind in ['onset','placebo']:
  at=(c[:,h]>=.25 if kind=='onset' else c[:,h]==0)&(c[:,h-1]<.05)
  if kind=='placebo':
   at=at&((np.arange(92)[:,None]+np.arange(c.shape[-1])[None,:])%10==0)
  day,loc=np.where(at)
  prev=v[day,h-1,loc];tr=prev-v[day,h-2,loc]
  dates=np.abs(np.arange(92)[None,:]-day[:,None])
  dprev=v[:,h-1,loc].T-prev[:,None]
  dtr=dprev-v[:,h-2,loc].T+v[day,h-2,loc,None]
  ds=s[:,h-1,loc].T-s[day,h-1,loc,None]
  dc=c[:,h-1,loc].T-c[day,h-1,loc,None]
  dist=(dprev/.10)**2+(dtr/.15)**2+(ds/150)**2+(dc/.05)**2+(dates/30)**2
  cand=(dates>=2)&(dates<=30)&(abs(dprev)<=.10)&(abs(dtr)<=.15)&(abs(ds)<=150)&(c[:,h-1,loc].T<.05)
  for cut in [0,.01,.05]:
   score=np.where(cand&(c[:,h,loc].T<=cut),dist,np.inf)
   ids=np.argsort(score,axis=1)[:,:3]
   weight=np.isfinite(np.take_along_axis(score,ids,axis=1))
   n=weight.sum(1)
   def avg(arr):
    return np.where(n>0,(arr*weight).sum(1)/np.maximum(n,1),np.nan)
   def lag(arr,j):return avg(arr[ids,h-j,loc[:,None]])
   y=v[day,h,loc]
   before=lag(v,1)
   after=lag(v,0)
   pred=np.maximum(0,prev+after-before)
   out.append(pd.DataFrame(dict(kind=kind,cut=cut,day=day,hour=h+8,cell=a['cell'][loc],n=n,prior=prev,prior_diff=before-prev,trend_diff=before-lag(v,2)-tr,solar_diff=lag(s,1)-s[day,h-1,loc],observed=y,estimated=pred,relief=pred-y,raw=after-y,strict=sub.max(0)[loc]==0)))
e=pd.concat(out,ignore_index=True)
e.to_csv('events.csv.gz',index=False)
summary=[]
for (kind,cut),b in e.groupby(['kind','cut']):
 for count in [1,3]:
  q=b[b.n>=count];g=q.groupby('cell').mean(numeric_only=True)
  summary.append(dict(kind=kind,cut=cut,min_controls=count,attempts=len(b),matched=len(q),pixels=len(g),days=q.day.nunique(),prior_diff=q.prior_diff.mean(),trend_diff=q.trend_diff.mean(),solar_diff=q.solar_diff.mean(),observed=q.observed.mean(),estimated=q.estimated.mean(),relief=q.relief.mean(),raw=q.raw.mean(),cell_median=g.relief.median(),mae=q.relief.abs().mean(),positive=(g.relief>0).mean()))
t=pd.DataFrame(summary);t.to_csv('summary.csv',index=False)
print(t.round(4).to_string(index=False))
