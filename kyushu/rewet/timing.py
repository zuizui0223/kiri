"""Exact mean of shifts of 1..30 days, wrapping the July series."""
import numpy as np,pandas as pd
from scipy.stats import false_discovery_control
from sklearn.metrics import roc_auc_score
r=np.load('july.npz');v=r['vpd'];c=r['cf'];l=np.load('rewet/lwc.npy')
s=pd.read_csv('rewet/local_0.5_10.csv')
w=(l>=10)&(c>=.25)
t,j=np.where((v[1:-24]>=.5)&(v[:-25]<.5)&~w[1:-24]);t+=1
hours=t[:,None]+np.arange(1,25)
by=np.bincount(j,minlength=len(s))
def avg(x):return np.bincount(j,weights=x,minlength=len(s))/by
amount=w*l
cum=np.vstack([np.zeros(len(s)),np.cumsum(amount,axis=0)])
dose=cum[t+25,j]-cum[t+1,j]
assert np.allclose(avg(dose),s.dose) and np.all(by==s.onsets)
# The 31 cyclic 24-h windows partition July for each onset.
expected=(amount.sum(0)[j]-dose)/30
s['date_null']=avg(expected)
s['timing']=np.log1p(s.dose)-np.log1p(s.date_null)
d=pd.read_csv('points.csv.gz').query("region!='other' and quality!='coarse'")
a=d[(d.target==0)&d.species.notna()].merge(s,on=['x','y','region'],validate='many_to_one')
out=[]
for region,q in a.groupby('region'):
 b=q.groupby('unit').agg(dict(z='mean',x='mean',y='mean',species='nunique',dose='mean',date_null='mean',timing='mean'))
 b['provider']=q.groupby('unit').datasetKey.agg(lambda x:x.mode().iloc[0])
 b['band']=np.floor(b.z/200);b['box']=np.floor(b.x/.5)*1000+np.floor(b.y/.5);b['rich']=np.minimum(5,b.species)
 y=b.index.isin(d[d.target==1].unit).astype(int)
 for k in ['dose','date_null','timing']:
  x=b[k].values
  rng=np.random.default_rng(61);u=den=cnt=0;z=np.zeros(9999)
  for ix in b.groupby(['provider','band','box','rich']).indices.values():
   if not np.ptp(y[ix]):continue
   yy=y[ix]-y[ix].mean();xx=x[ix]-x[ix].mean()
   u+=xx@yy;den+=yy@yy;cnt+=len(ix)
   z+=rng.permuted(np.broadcast_to(xx,(9999,len(ix))),axis=1)@yy
  out.append([region,k,len(b),y.sum(),roc_auc_score(y,x),cnt,u/den/x.std(),(1+(np.abs(z)>=abs(u)-1e-12).sum())/10000])
f=pd.DataFrame(out,columns='region metric grids cases auc matched_n delta_sd p'.split())
f['q']=false_discovery_control(f.p)
print(f.to_string(index=False));f.to_csv('rewet/timing.csv',index=False)
