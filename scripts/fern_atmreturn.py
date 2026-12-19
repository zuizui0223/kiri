"""Hourly recovery after cloud return. Regional weather, no leaf observations."""
from pathlib import Path
import numpy as np,pandas as pd,glob
Path('results/return').mkdir(exist_ok=True,parents=True)
with np.load('phase/context.npz') as a:
 tr,it,times,rain,hours,daily,den,oldV,oldS=[a[k] for k in 'tr it times rain hours daily den vpd sun'.split()]
files=sorted(glob.glob('post??.npz'))
assert len(files)==20
tt=np.concatenate([np.load(f)['t'] for f in files])
assert np.array_equal(tt,tr) and len(tr)==70128
assert {str(np.load(f)['ev']) for f in files}=={'evaporation'}
def data(k):
 a=np.concatenate([np.load(f)['v'+str(k)] for f in files])
 assert a.shape==(70128,17,13) and np.isfinite(a).all()
 return ((a[:,1:,1:]+a[:,:-1,1:]+a[:,1:,:-1]+a[:,:-1,:-1])/4).reshape(len(tr),192)
def sat(t):
 t=t-273.15
 return .6108*np.exp(17.27*t/(t+237.3))
T=data(0)
dew=data(1)
V=np.maximum(0,sat(T)-sat(dew))
H=100*np.minimum(1,sat(dew)/sat(T))
A=sat(dew)
assert np.allclose(V[it],oldV,atol=.0001)
files=sorted(glob.glob('tcc??.npz'))
assert len(files)==20 and np.array_equal(np.concatenate([np.load(f)['t'] for f in files]),tr)
C=data(0)
assert C.min()>=-.001 and C.max()<=1.001
cells=np.load('grid.npy')
idx=np.arange(24,len(tr)-6)
month=tr.astype('datetime64[M]').astype(int)%12
year=tr.astype('datetime64[Y]').astype(int)
wet=np.cumsum(rain>=.1,axis=0,dtype='i4')
cv=V.cumsum(axis=0,dtype=float)
metrics=['dV1','dRH1','dV3','dRH3','dryhours','break6_pp','RH90_pp','dT1','dEA1','preV','rapid_pp','dryhours2']
def outcomes(t,c):
 v=V[t-1,c];rh=H[t-1,c]
 future=V[t[:,None]+np.arange(6),c[:,None]]
 dry=np.cumprod(future>=.5,axis=1).sum(1)
 stays=(future[:,:-1]<.5)&(future[:,1:]<.5)
 dry2=np.where(stays.any(1),stays.argmax(1),6)
 return np.column_stack([future[:,0]-v,H[t,c]-rh,future[:,2]-v,H[t+2,c]-rh,dry,100*(dry<6),100*(H[t[:,None]+np.arange(6),c[:,None]].max(1)>=90),T[t,c]-T[t-1,c],A[t,c]-A[t-1,c],V[t-2,c]-V[t-3,c],100*(future[:,0]<=v-.2),dry2])
rows=[];arms={}
def fit(name,t,c,x,load,satmode=False,date=False):
 # Match exactly within cell, month and local hour. Retain only strata with both arms.
 g=(c*12+month[t])*24+t%24
 if satmode:g=c*4+month[t]//3
 yes=np.bincount(g,weights=x,minlength=60000)
 no=np.bincount(g,weights=1-x,minlength=60000)
 ok=(yes[g]>0)&(no[g]>0)
 t,c,x,load=[v[ok] for v in (t,c,x,load)]
 if len(t)<80:
  print('insufficient',name,len(t));return
 Y=outcomes(t,c)
 cov=[V[t-1,c],V[t-1,c]**2,H[t-1,c],T[t-1,c],V[t-1,c]-V[t-2,c],H[t-1,c]-H[t-2,c],C[t-1,c],C[t-2,c],load,load**2]
 cov.extend([(year[t]==y).astype(float) for y in np.unique(year[t])[1:]])
 if satmode:cov.extend([(month[t]==m).astype(float) for m in np.unique(month[t])])
 z=np.column_stack([x,*cov,Y]).astype(float)
 groups=[np.unique(g[ok],return_inverse=True)[1].ravel()]
 if date:groups.append(np.unique(t//24,return_inverse=True)[1].ravel())
 for j in range(150 if date else 1):
  change=0
  for group in groups:
   n=np.bincount(group)
   for v in z.T:
    mu=(np.bincount(group,weights=v)/n)[group]
    v-=mu
    change=max(change,np.abs(mu).max())
  if change<1e-7:break
 if date and change>1e-4:
  print('date convergence',change);return
 X=z[:,:-len(metrics)];Z=z[:,-len(metrics):]
 u=X[:,0]-X[:,1:]@np.linalg.lstsq(X[:,1:],X[:,0],rcond=1e-10)[0]
 assert u@u>1
 beta=u@Z/(u@u)
 err=Z-X@np.linalg.lstsq(X,Z,rcond=1e-10)[0]
 scores=u[:,None]*err/(u@u)
 def var(k):
  _,ind=np.unique(k,return_inverse=True)
  n=ind.max()+1
  mat=np.zeros((n,len(metrics)))
  np.add.at(mat,ind.ravel(),scores)
  return (mat**2).sum(0)*n/(n-1)
 week=t//168
 va,vb=var(week),var(c)
 vv=va+vb-var(week*192+c)
 se=np.sqrt(np.where(vv>0,vv,np.maximum(va,vb)))
 if name in ('high','lower'):arms[name]=(beta,scores,week,c)
 if name=='lower' and 'high' in arms:
  b1,s1,w1,c1=arms['high']
  scores=np.concatenate([s1,-scores])
  ce=np.concatenate([c1,c]);we=np.concatenate([w1,week])
  v1,v2=var(we),var(ce)
  v3=v1+v2-var(we*192+ce)
  s3=np.sqrt(np.where(v3>0,v3,np.maximum(v1,v2)))
  for k,di,sd in zip(metrics,b1-beta,s3):
   rows.append(['high_minus_lower',k,len(we),np.nan,len(set(ce)),len(set(we)),np.nan,np.nan,di,di-1.96*sd,di+1.96*sd])
 for i,k in enumerate(metrics):
  rows.append([name,k,len(x),int(x.sum()),len(set(c)),len(set(week)),Y[x==0,i].mean(),Y[x==1,i].mean(),beta[i],beta[i]-1.96*se[i],beta[i]+1.96*se[i]])
def test(name,source='ERA',cut=6,high=True,threshold=.50,day=False,date=False,prior=12):
 if source=='ERA':
  t,c=np.where((wet[idx+5][:,cells]==wet[idx-prior-1][:,cells])&(V[idx-1][:,cells]>=.5)&(C[idx-1][:,cells]<=.25))
  t=idx[t];c=cells[c]
  frac=C[t,c]
 else:
  ti,c=np.where((den>=50)&np.isin(np.arange(192)[None,:],cells))
  t=it[ti];frac=daily[ti,c] if source=='S2' else C[t,c]
 load=cv[t-1,c]-cv[t-prior-1,c]
 ok=(wet[t+5,c]==wet[t-prior-1,c])&(V[t-1,c]>=.5)&(C[t-1,c]<=.25)&((frac<=.25)|(frac>=threshold))
 ok&=(load>=cut) if high else (load<cut)
 if day:ok&=(((t+9)%24)>=8)&(((t+9)%24)<=15)
 fit(name,t[ok],c[ok],(frac[ok]>=threshold).astype(float),load[ok],source!='ERA',date)
test('high')
test('lower',high=False)
test('day',day=True)
test('dense',threshold=.75)
test('load9',cut=9)
test('load3',cut=3)
test('date',date=True)
test('S2',source='S2')
test('ERA_overpass',source='matched')
test('S2_load3',source='S2',cut=3)
res=pd.DataFrame(rows,columns='sample metric n onset cells weeks clear_raw onset_raw diff lo hi'.split())
print('BEGINATM')
print(res.to_csv(index=False,float_format='%.7g'))
print('ENDATM')
res.to_csv('results/return/atmosphere.csv',index=False)
