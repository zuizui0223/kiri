import numpy as np,pandas as pd
a=np.load('july.npz')
v,c,s=[a[k].reshape(31,24,-1) for k in ('vpd','cf','solar')]
out=[]
for h in range(2,9): # 11-17 JST
 day,loc=np.where((c[:,h]>=.25)&(c[:,h-1]<.05))
 prev=v[day,h-1,loc];tr=prev-v[day,h-2,loc]
 dates=np.abs(np.arange(31)[None,:]-day[:,None])
 dp=v[:,h-1,loc].T-prev[:,None]
 dt=dp-v[:,h-2,loc].T+v[day,h-2,loc,None]
 ds=s[:,h-1,loc].T-s[day,h-1,loc,None]
 dc=c[:,h-1,loc].T-c[day,h-1,loc,None]
 dist=(dp/.10)**2+(dt/.15)**2+(ds/150)**2+(dc/.05)**2+(dates/30)**2
 cand=(dates>=2)&(abs(dp)<=.10)&(abs(dt)<=.15)&(abs(ds)<=150)&(c[:,h-1,loc].T<.05)
 for cut in [0,.05]:
  for window in [1,3]:
   if h+window>9:continue
   score=np.where(cand&(c[:,h:h+window].max(1)[:,loc].T<=cut),dist,np.inf)
   ids=np.argsort(score,axis=1)[:,:3]
   w=np.isfinite(np.take_along_axis(score,ids,axis=1))
   n=w.sum(1)
   def lag(j):return (v[ids,h+j,loc[:,None]]*w).sum(1)/np.maximum(n,1)
   pred=np.maximum(0,np.array([prev+lag(j)-lag(-1) for j in range(window)]).T)
   obs=np.array([v[day,h+j,loc] for j in range(window)]).T
   r=pd.DataFrame(dict(day=day,h=h+9,site=loc,n=n,cut=cut,window=window,obs=obs.mean(1),pred=pred.mean(1),gap=lag(-1)-prev))
   r['relief']=r.pred-r.obs
   for q in [.3,.5,.75,1.]:
    tag=str(int(100*q))
    x=pred>=q;y=obs>=q
    r['avoid'+tag]=(x&~y).sum(1)
    r['reverse'+tag]=(y&~x).sum(1)
    r['hours'+tag]=x.sum(1)-y.sum(1)
    r['load'+tag]=(np.maximum(pred-q,0)-np.maximum(obs-q,0)).sum(1)
    def longest(z):
     run=np.zeros(len(z),int);peak=run.copy()
     for val in z.T:
      run=(run+1)*val;peak=np.maximum(peak,run)
     return peak
    r['run'+tag]=longest(x)-longest(y)
    r['risk'+tag]=x.sum(1)
   r.loc[n==0,r.columns[6:]]=np.nan
   out.append(r)
e=pd.concat(out)
d=pd.read_csv('points.csv.gz')
p=pd.read_csv('sites.csv').reset_index(names='site').merge(d[['x','y','region']].drop_duplicates())
p['cloud']=(a['cf']>=.25).sum(0);p['sub']=a['sub'].mean(0)
p['ambient']=v[:,0:9].mean((0,1))
e=e.merge(p[['region','site']])
e.to_csv('events.csv.gz',index=False)
stats=[]
for key,u in e.groupby(['region','cut','window']):
 b=u[u.n>0]
 if not len(b):continue
 t=b.groupby('day').relief.agg(['sum','size']).values
 boot=t[np.random.default_rng(42).integers(len(t),size=(5000,len(t)))].sum(1)
 lo,hi=np.percentile(boot[:,0]/boot[:,1],[2.5,97.5])
 for j in ['30','50','75','100']:
  stats.append([*key,len(u),len(b),b.site.nunique(),len(t),b.obs.mean(),b.pred.mean(),b.relief.mean(),lo,hi,b.gap.mean(),int(j)/100,*[b[k+j].sum() for k in ['risk','avoid','reverse','hours','load','run']]])
m=pd.DataFrame(stats,columns='region cut window attempts n sites days obs pred relief lo hi prior_gap threshold risk avoided reverse net_hours net_load net_run'.split())
m.to_csv('weather.csv',index=False)
print(m.round(4).to_string(index=False))
p.to_csv('site_metrics.csv',index=False)
