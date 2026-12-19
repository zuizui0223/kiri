"""Annual VPD burden and matched cloud contrasts. Regional weather, no leaf observations."""
from pathlib import Path
import numpy as np,pandas as pd,glob
Path('results/annual').mkdir(exist_ok=True,parents=True)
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

# UTC calendar years, same month/hour comparison. All available years contain the complete calendar.
yr=tr.astype('datetime64[Y]').astype(int)+1970
month=tr.astype('datetime64[M]').astype(int)%12
hour=tr.astype(int)%24
slot=month*24+hour
order=np.argsort(slot)
groups=np.split(order,np.flatnonzero(np.diff(slot[order]))+1)
years=np.arange(2018,2026)
out=[]
weights=np.full((len(tr),192),np.nan,dtype=np.float32)
for c in cells:
 v=V[:,c].astype(float)
 temp=T[:,c].astype(float)
 cloud=C[:,c]
 dry=rain[:,c]<.1
 clear=dry&(cloud<=.25)
 cloudy=dry&(cloud>=.50)
 day=((hour+9)%24>=7)&((hour+9)%24<18)
 dry6=np.convolve(dry.astype(int),np.ones(6,dtype=int),'full')[:len(v)]==6
 records={y:dict(cell=c,year=y) for y in years}
 def save(name,ii,val):
  sums=np.bincount(yr[ii]-2018,weights=np.broadcast_to(val,len(ii)),minlength=8)
  for y,a in zip(years,sums):records[y][name]=a
 allidx=np.arange(len(v))
 for k,vals in dict(total=v,dryV=v*dry,dryHours=dry,cloudHours=cloudy,clearHours=clear).items():
  save(k,allidx,vals)
 for h,tag in [(.5,'05'),(1.,'10'),(1.5,'15')]:
  save('excess'+tag,allidx,np.maximum(0,v-h))
  save('high'+tag,allidx,v>=h)
  save('dryHigh'+tag,allidx,(v>=h)&dry)
  save('dryExcess'+tag,allidx,np.maximum(0,v-h)*dry)
 # Calipers are applied before nearest-neighbour selection. No use of current VPD in matching.
 cat=[]
 lag=np.roll(v,1);lagT=np.roll(temp,1);lag3=np.roll(v,3)
 priorClear=np.roll(cloud,1)<=.25

 for ids in groups:
  i=ids[dry[ids]&(ids>=3)]
  j=ids[clear[ids]&(ids>=3)]
  if not len(j):continue
  def diff(z):return z[i,None]-z[j]
  dv=abs(diff(lag))
  dt=abs(diff(lagT))
  dv3=abs(diff(lag3))
  other=diff(yr)!=0
  dist=(dv/.2)**2+(dt/3)**2+(dv3/.3)**2
  dist[~(other&(dv<=.2)&(dt<=3)&(dv3<=.3))]=np.inf
  n=min(len(j),5)
  pick=np.argpartition(dist,n-1,axis=1)[:,:n]
  finite=np.isfinite(np.take_along_axis(dist,pick,axis=1))
  keep=finite.sum(1)>=3
  if not keep.any():continue
  u=i[keep];ref=j[pick[keep]]
  valid=finite[keep]
  wt=valid/valid.sum(1)[:,None]
  alt=np.maximum(0,v[u-1,None]+v[ref]-v[ref-1])
  p=((alt>=1)*wt).sum(1)
  weights[u,c]=p
  row={'t':u,'expected':p,'load_diff':(np.maximum(0,alt-1)*wt).sum(1)-np.maximum(0,v[u]-1),
       'direct':((v[ref]>=1)*wt).sum(1)-(v[u]>=1),'before':v[u-1]-(v[ref-1]*wt).sum(1),
       'temp_before':temp[u-1]-(temp[ref-1]*wt).sum(1)}
  for h,tag in [(.5,'05'),(1.,'10'),(1.5,'15')]:
   risk=((alt>=h)*wt).sum(1)
   row['gross'+tag]=risk*(v[u]<h)
   row['reverse'+tag]=(1-risk)*(v[u]>=h)
   row['net'+tag]=risk-(v[u]>=h)
  # Require both members of each contrast to be dry throughout the prior six hours.
  pool=wt*dry6[ref]
  mass=pool.sum(1)
  both=dry6[u]&((pool>0).sum(1)>=3)
  row['bothN']=both
  row['bothNet']=both*((pool*(alt>=1)).sum(1)/np.maximum(mass,1e-9)-(v[u]>=1))
  row['startN']=priorClear[u]
  row['startNet']=priorClear[u]*row['net10']
  row['persistNet']=(~priorClear[u])*row['net10']
  cat.append(pd.DataFrame(row))
 a=pd.concat(cat,ignore_index=True)
 i=a.t.values
 m=cloudy[i]
 save('matched',i,m)
 save('matched_clear',i,clear[i])
 save('placebo',i,a.net10.values*clear[i])
 save('dayNet',i,a.net10.values*m*day[i])
 save('nightNet',i,a.net10.values*m*~day[i])
 save('sixNet',i,a.net10.values*m*dry6[i])
 save('sixMatched',i,m*dry6[i])
 save('actual',i,m&(v[i]>=1))
 for k in a.columns[1:]:
  save(k,i,a[k].values*m)
 out.extend(records.values())
df=pd.DataFrame(out)
assert len(df)==528 and np.allclose(df.net10,df.gross10-df.reverse10) and np.allclose(df.net10,df.expected-df.actual)
assert np.allclose(df.net10,df.dayNet+df.nightNet)
assert (df.matched>0).all()
df.to_csv('results/annual/cell_year.csv',index=False)
reg=df.groupby('cell').mean().drop(columns='year')
reg['support']=reg.matched/reg.cloudHours
reg['placebo_scaled']=reg.placebo/reg.matched_clear*reg.matched
reg['net_rate']=reg.net10/reg.matched*1000
reg['lag_bias']=reg.before/reg.matched
reg['T_bias']=reg.temp_before/reg.matched
reg['adjNet']=reg.net10-reg.placebo_scaled
reg['cfHigh']=reg.dryHigh10+reg.net10
print('BEGINBYCELL')
print(reg[['total','excess10','high10','dryHigh10','cloudHours','matched','gross10','reverse10','net10','adjNet','dayNet','nightNet','bothNet','startNet','lag_bias','T_bias']].to_csv(float_format='%.7g'))
print('ENDBYCELL')
reg.to_csv('results/annual/regions.csv')
for name,tab in [('YEAR',df.groupby('year').mean().drop(columns='cell')),('SUMMARY',reg.describe().T)]:
 print('BEGIN'+name);print(tab.to_csv(float_format='%.7g'));print('END'+name)
