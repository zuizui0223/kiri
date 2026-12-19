"""After rain. One early satellite observation per regional drying event.
Meteorological outcomes have ERA5 resolution. No local moisture is measured."""
from pathlib import Path
import numpy as np,pandas as pd,glob
Path('results/post').mkdir(exist_ok=True,parents=True)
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
V=np.maximum(0,sat(T)-sat(data(1)))
S=np.maximum(0,data(2)/1e6)
E=-1000*data(3)
assert np.allclose(V[it],oldV,atol=.0001) and np.allclose(S[it]/.0036,oldS,atol=.005)
assert 0<E.mean()<1 and E.min()>-2 and E.max()<5
print('hourly E, upward positive',E.min(),E.mean(),E.max())
# ERA5 grid cells contributing to the original panel.
panel=pd.read_csv('postpanel.csv')
cells=np.sort(panel.cell.unique().astype(int))
print('panel cells',len(cells))
iswet=rain>=.1
# prefix counts up to and including each hour
nw=np.cumsum(iswet,axis=0,dtype='i4')
def sums(A,i,j,k):
 return A[i[:,None]+np.arange(1,k+1),j[:,None]].sum(1,dtype=float)
def response(i,j,k):
 return np.column_stack([sums(a,i,j,k) for a in [V,S,E]])
# Eligible ends from the full hourly record, with no repeated hourly observations per event.
r,c=np.where(iswet[:-48]&(~iswet[1:-47]))
use=np.isin(c,cells)&(r>=6)
r,c=r[use],c[use]
stats=[];regional=pd.DataFrame({'cell':cells})
for h in (6,12,24,48):
 keep=nw[r+h,c]==nw[r,c]
 y=response(r[keep],c[keep],h)
 by=pd.DataFrame(y,columns=[v+str(h) for v in ['v','s','e']]).assign(cell=c[keep]).groupby('cell')
 means=by.mean()
 means['events'+str(h)]=by.size()
 regional=regional.merge(means.reset_index(),on='cell',validate='1:1')
 print('events',h,len(y),y.mean(0))
assert len(regional)==len(cells)
regional.to_csv('regional.csv',index=False)
# The first six hours are used to avoid measuring cloud near the end of a long window.
a,b=np.where((den>=50)&(hours>=1)&(hours<=6)&np.isin(np.arange(192)[None,:],cells))
end=it[a]-hours[a,b]
keep=(end>=6)&(end+48<len(tr))
a,b,end=a[keep],b[keep],end[keep]
assert np.all(iswet[end,b]) and len(set(zip(end,b)))==len(a)
lag=it[a]-end
frac=daily[a,b]
month=times[a].astype('datetime64[M]').astype(int)%12
year=times[a].astype('datetime64[Y]').astype(int)
rain6=sums(rain,end-6,b,6)
preV=sums(V,end-6,b,6)
preT=T[end,b]
assert np.all((times[a].astype(int)%24)==2)
def residual(z,groups):
 base=z.astype(float).copy()
 z=base.copy()
 for j in range(200):
  step=0.
  for g in groups:
   w=np.bincount(g)
   means=np.zeros((len(w),z.shape[1]))
   np.add.at(means,g,z)
   delta=(means/np.maximum(w[:,None],1))[g]
   step=max(step,np.abs(delta).max())
   z-=delta
  if step<1e-8:break
 if step>1e-7:
  from scipy.sparse import hstack,csr_matrix
  from scipy.sparse.linalg import lsqr
  A=hstack([csr_matrix((np.ones(len(g)),(np.arange(len(g)),g))) for g in groups]).tocsr()
  z=base-A@np.column_stack([lsqr(A,v,atol=1e-12,btol=1e-12,iter_lim=10000)[0] for v in base.T])
  assert max(abs(np.bincount(g,weights=v)).max() for g in groups for v in z.T)<1e-5
 return z
def fit(h,mode,mask,start,length):
 i=mask
 group=[b*12+month,lag*12+month,year]
 if mode=='date':group=[b,lag,a]
 i=mask.copy()
 while True:
  before=i.sum()
  for g in group:i&=np.bincount(g[i],minlength=g.max()+1)[g]>1
  if before==i.sum():break
 if i.sum()<40:
  print('sparse',h,mode,i.sum())
  return
 outcome=response(start[i],b[i],length)
 x=frac[i]
 if mode=='binary':x=(x>=.75).astype(float)/2
 cov=np.column_stack([np.log1p(rain6),np.log1p(rain[end,b]),preV,preT])[i]
 Z=residual(np.column_stack([x,cov,outcome]),[np.unique(g[i],return_inverse=True)[1].ravel() for g in group])
 X=Z[:,:5];Y=Z[:,5:]
 u=X[:,0]-X[:,1:]@np.linalg.lstsq(X[:,1:],X[:,0],rcond=None)[0]
 if u@u<1e-6:return
 beta=u@Y/(u@u)
 err=Y-X@np.linalg.lstsq(X,Y,rcond=None)[0]
 # two-way clustered sandwich variance by calendar week and by spatial cell
 scores=u[:,None]*err/(u@u)
 def var(z):
  _,idx=np.unique(z,return_inverse=True)
  n=idx.max()+1
  v=np.zeros((n,3))
  np.add.at(v,idx.ravel(),scores)
  return (v*v).sum(0)*n/(n-1)
 week=it[a[i]]//168
 vw,vc=var(week),var(b[i])
 vcov=vw+vc-var(week*192+b[i])
 se=np.sqrt(np.where(vcov>0,vcov,np.maximum(vw,vc)))
 for j,name in enumerate(['vpd_kPah','solar_MJm2','net_evap_mm']):
  obs=outcome[:,j];x=frac[i]
  stats.append([mode,h,name,len(x),len(set(b[i])),len(set(week)),(x<=.25).sum(),(x>=.75).sum(),obs[x<=.25].mean(),obs[x>=.75].mean(),obs.mean(),beta[j]*.5,(beta[j]-1.96*se[j])*.5,(beta[j]+1.96*se[j])*.5])
same=nw[end+48,b]==nw[end,b]
for h in [6,12,24,48]:
 good=nw[end+h,b]==nw[end,b]
 fit(h,'post',good,end,h)
 fit(h,'same48',same,end,h)
 if h<48:fit(h,'after_image',same,it[a],h)
 fit(h,'rain1mm',good&(rain6>=1),end,h)
 fit(h,'dense',good&(den[a,b]>=1000),end,h)
 fit(h,'binary',good&((frac<=.25)|(frac>=.75)),end,h)
 fit(h,'date',good,end,h)
results=pd.DataFrame(stats,columns='subset hours metric events cells weeks clear_n cloudy_n clear_mean cloudy_mean mean delta50 lo hi'.split())
results.to_csv('results/post/weather.csv',index=False)
print('BEGINWEATHER')
print(results.to_csv(index=False,float_format='%.7g'))
print('ENDWEATHER')
