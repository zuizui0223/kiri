import numpy as np,pandas as pd
d=pd.read_csv('results/heights.csv.gz')
low=lambda v:v.between(0,3000)
d=d[low(d.u0)!=low(d.d0)].copy()
d['up']=low(d.u0)
d['fromA']=d.up==d.forward
rng=np.random.default_rng(955);rows=[]
for m in [10,20,30,40,50,0]:
 ix=np.full(len(d),m//10) if m else np.clip(np.floor(d.travel/10+.5).astype(int).values,1,5)
 def at(k):return pd.Series(d[[k+str(i) for i in range(0,60,10)]].values[np.arange(len(d)),ix],index=d.index)
 x,y=at('u'),at('d')
 d['arrive']=low(y.where(d.up,x)).astype(int)
 d['loss']=(~low(x.where(d.up,y))).astype(int)
 d['swap']=d.arrive*d.loss
 q=d[x.notna()&y.notna()&(d.travel.between(5,55) if not m else True)]
 for site,g in [('total',q),*q.groupby('site')]:
  k,ix=np.unique(g.groupby(['a','b','fromA']).ngroup(),return_inverse=True)
  dates,j=np.unique(g.date,return_inverse=True);n=len(dates)
  W=np.vstack([np.ones(n),rng.multinomial(n,np.ones(n)/n,2000)]).astype(float)
  def c(v,flag):
   a=g.up.values==flag;A=np.zeros((n,len(k)));np.add.at(A,(j[a],ix[a]),v[a]);return W@A
  A=c(np.ones(len(g)),True);B=c(np.ones(len(g)),False)
  for name in ['arrive','loss','swap']:
   X=c(g[name].values,True);Y=c(g[name].values,False)
   with np.errstate(divide='ignore',invalid='ignore'):
    r=np.nansum((X*B-Y*A)/(A+B),axis=1)/np.nansum(A*B/(A+B),axis=1)
   ok=(A[0]*B[0])>0
   if ok.any():rows.append([site,m,name,len(g),ok.sum(),(A[0]+B[0])[ok].sum(),r[0],*np.nanquantile(r[1:],[.025,.975]),np.isfinite(r[1:]).sum()])
pd.DataFrame(rows,columns='site minutes metric n strata supported delta lo hi valid'.split()).to_csv('results/reversal.csv',index=False)
