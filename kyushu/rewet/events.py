import numpy as np,pandas as pd
a=np.load('july.npz')
v,c=a['vpd'],a['cf'];l=np.load('rewet/lwc.npy')
s=pd.read_csv('site_metrics.csv')
assert np.allclose(s.ambient,v.reshape(31,24,-1)[:,:9].mean((0,1)))
def longest(x):
 n=np.zeros(x.shape[1],int);m=n.copy()
 for r in x:
  n=(n+1)*r;m=np.maximum(m,n)
 return m
rows=[]
for threshold,water in [(.5,10),(.3,10),(.75,10),(.5,1),(.5,30)]:
 wet=(l>=water)&(c>=.25)
 dry=v>=threshold
 t,j=np.where(dry[1:-24]&~dry[:-25]&~wet[1:-24]);t+=1
 at=t[:,None]+np.arange(1,25)
 post=wet[at,j[:,None]]
 hit=post.any(1);wait=np.where(hit,post.argmax(1)+1,24)
 n=np.bincount(j,minlength=len(s))
 def avg(vals):return np.bincount(j,weights=vals,minlength=len(s))/np.where(n>0,n,np.nan)
 # benchmark same time of day across all other day rotations
 null=np.mean([wet[(at+24*i)%744,j[:,None]].any(1) for i in range(1,31)],axis=0)
 dose=(l[at,j[:,None]]*post).sum(1)
 q=s.copy()
 q['onsets']=n;q['peak']=longest(dry);q['wet_hours']=wet.sum(0)
 q['dry_hours']=dry.sum(0);q['burden']=np.maximum(0,v-threshold).sum(0)
 q['return24']=avg(hit);q['return6']=avg(post[:,:6].any(1))
 q['wait']=avg(wait);q['dose']=avg(dose);q['excess']=avg(hit-null)
 q['strict']=a['sub'].max(0)==0
 q['threshold']=threshold;q['water']=water
 q.to_csv(f'rewet/local_{threshold}_{water}.csv',index=False)
 assert np.all((wait>=1)&(wait<=24)) and (post.sum(1)>=hit).all()
 for reg,b in q.groupby('region'):
  sel=np.isin(j,b.site);h=sel&hit
  rows.append([reg,threshold,water,len(b),sum(b.onsets>0),sum(sel),sum(h),hit[sel].mean(),null[sel].mean(),wait[sel].mean(),b.peak.median(),b.wet_hours.median(),b.strict.sum(),b.return24.mean(),b.wait.mean(),b.dose.mean()])
r=pd.DataFrame(rows,columns='region vpd water sites eligible onsets hits fraction shifted capped_wait median_peak median_wet strict mean_site_return mean_site_wait mean_site_dose'.split())
r.to_csv('rewet/weather.csv',index=False);print(r.round(3).to_string(index=False))
