"""Compute cloud frequencies within ERA5-defined meteorological subsets."""
import glob,numpy as np,pandas as pd
from pyproj import Transformer
from pathlib import Path
Path('dry').mkdir(exist_ok=True)
files=sorted(glob.glob('weather??.npz'))
assert len(files)==16
def field(k):
 t=np.concatenate([np.load(f)['t'+str(k)] for f in files])
 a=np.concatenate([np.load(f)['v'+str(k)] for f in files])
 assert np.all(np.diff(t)>np.timedelta64(0,'h')) and np.isfinite(a).all()
 # Bilinear interpolant at the midpoint of each 0.25 degree block.
 a=((a[:,1:,1:]+a[:,:-1,1:]+a[:,1:,:-1]+a[:,:-1,:-1])/4).reshape(len(t),192)
 return t,a
times,temp=field(0)
td,dew=field(1)
ts,solar=field(2)
tc,tcc=field(3)
tr,rain=field(4)
assert len(times)==1364 and (times==td).all() and (times==ts).all()
assert np.array_equal(tr,np.arange(np.datetime64('2018-01-01T00','h'),np.datetime64('2026-01-01T00','h')))
assert np.all((temp>200)&(temp<340)) and np.all((dew>200)&(dew<340))
def sat(t):
 t=t-273.15
 return .6108*np.exp(17.27*t/(t+237.3))
vpd=np.maximum(0,sat(temp)-sat(dew))
sun=np.maximum(0,solar/3600)
assert sun.max()<1500 and rain.min()*1000>=-.001 and tcc.min()>=-.001 and tcc.max()<=1.001
rain=np.maximum(0,rain*1000)
it=tr.searchsorted(times)
# Consecutive hours through the observation below the hourly rain threshold.
last=np.maximum.accumulate(np.where(rain>=.1,np.arange(len(tr))[:,None],-1),axis=0)
hours=it[:,None]-last[it]
assert it.min()>=24
look=times[:,None]-np.arange(6)
ic=tc.searchsorted(look)
assert (tc[ic]==look).all()
run=((tcc[ic]>=.5).cumprod(axis=1)).sum(axis=1)
assert run.min()>=0 and run.max()<=6
masks={'highV':vpd>=np.quantile(vpd,.75,axis=0),'bright':sun>=np.quantile(sun,.75,axis=0),
 'norain':hours>=1,'dry24':hours>=24,'dry72':hours>=72,'V1':vpd>=1,'S600':sun>=600}
masks['both']=masks['highV']&masks['bright']&masks['norain']
masks['dry6']=hours>=6
masks['dryshade']=masks['dry24']&(run>=3)
exposure=pd.DataFrame({'cell':np.arange(192),'qV':np.quantile(vpd,.75,axis=0),'qS':np.quantile(sun,.75,axis=0),
 'meanV':vpd.mean(0),'meanS':sun.mean(0),'norain_share':masks['norain'].mean(0),'dry_share':masks['dry24'].mean(0),
 'run_mean':(run*masks['dry24']).sum(0)/np.maximum(masks['dry24'].sum(0),1)})
print(exposure.describe().to_string())
exposure.to_csv('dry/exposure.csv',index=False)
transform=Transformer.from_crs(32652,4326,always_xy=True)
tiles=sorted(glob.glob('5????.npz'))
assert len(tiles)==17,tiles
# Alternative: first subtract the simultaneous cell mean, then weight over dates.
num=np.zeros((len(times),192));den=np.zeros_like(num)
seen=set()
for tile in tiles:
 with np.load(tile) as d:
  keys=d['key']
  if not len(keys):continue
  keep=(keys//15000%15==7)&(keys%15000%15==7)&~np.isin(keys,list(seen))
  keys=keys[keep]
  if not len(keys):continue
  seen.update(keys.tolist())
  lon,lat=transform.transform(498010+20*(keys%15000),3769990-20*(keys//15000))
  code=np.floor((lat-30)*4).astype(int)*12+np.floor((lon-129)*4).astype(int)
  for t,v in zip(times.searchsorted(d['t']),d['scl'][:,keep]):
   num[t]+=np.bincount(code,weights=(v==8)|(v==9),minlength=192)
   den[t]+=np.bincount(code,weights=(v>=2)&(v<=11),minlength=192)
daily=num/np.maximum(den,1)
def fields(keys,scl,t):
 order=np.argsort(t,kind="stable")
 t=t[order];scl=scl[order]
 rows,cols=keys//15000,keys%15000
 lon,lat=transform.transform(498010+20*cols,3769990-20*rows)
 x,y=(lon-129)*4,(lat-30)*4
 u,v=x%1,y%1
 a,b=np.floor(x).astype(int),np.floor(y).astype(int)
 assert a.min()>=0 and a.max()<12 and b.min()>=0 and b.max()<16
 grid=b*13+a
 cell=b*12+a
 valid=(scl>=2)&(scl<=11)
 cloud=((scl==8)|(scl==9)).astype('f4')
 count=valid.sum(0)
 raw=cloud.sum(0)/count
 out={'key':keys,'cell':cell,'reference':(rows%15==7)&(cols%15==7),'raw':raw,'count':count}
 ti=times.searchsorted(t)
 assert np.array_equal(times[ti],t)

 daily_ok=den[ti[:,None],cell]>=5
 centered=cloud-daily[ti[:,None],cell]
 def mean(k,values,ok):
  n=ok.sum(0)
  out['n_'+k]=n
  out[k]=np.divide(np.sum(values*ok,axis=0,dtype=float),n,out=np.full(len(keys),np.nan),where=n>0)
 def sub(k,mask):
  active=valid&mask
  mean(k,cloud,active)
  if k in ('highV','bright','norain','dry24'):
   mean('daily_'+k,centered,active&daily_ok)
 mean('daily',centered,valid&daily_ok)
 for k,m in masks.items():
  sub(k,m[ti[:,None],cell])
 # Joint duration index. Require dry spell; count run hours only at S2-cloudy pixels.
 dry=valid&masks['dry24'][ti[:,None],cell]
 length=run[ti[:,None],cell]/6
 mean('lasting',cloud*length,dry)
 mean('daily_lasting',centered*length,dry&daily_ok)
 mean('regional',length,dry)
 mean('run3',cloud*(length>=.5),dry)
 # Adjacent acquisitions during one uninterrupted dry episode. Both must be valid.
 gap=np.diff(t).astype('timedelta64[h]').astype(int)[:,None]
 pair=(gap>=24)&(gap<=168)&valid[1:]&valid[:-1]&(hours[ti[1:,None],cell]>gap)
 mean('repeat',cloud[1:]*cloud[:-1],pair)
 mean('again',cloud[1:],pair&(cloud[:-1]>0))
 # Month-preserving time-shift control.
 mo=t.astype('datetime64[M]').astype(int)%12
 perm=np.arange(len(t))
 for m in range(12):
  idx=np.flatnonzero(mo==m)
  perm[idx]=np.roll(idx,len(idx)//2)
 for k in ['highV','bright','norain']:
  sub('shift_'+k,masks[k][ti[perm,None],cell])
 mean('shift_lasting',cloud*length[perm],valid&masks['dry24'][ti[perm,None],cell])
 return pd.DataFrame(out)
parts=[]
for tile in tiles:
 with np.load(tile) as d:
  keys=d['key']
  print(tile,len(keys),flush=True)
  if not len(keys):continue
  scl=d['scl']
  for i in range(0,len(keys),2500):
   parts.append(fields(keys[i:i+2500],scl[:,i:i+2500],d['t']))
p=pd.concat(parts,ignore_index=True).drop_duplicates('key',keep='first')

print('unique',len(p),'reference',p.reference.sum())
assert len(p)==226204 and p.reference.sum()==225208
# Fixed full-resolution unweighted mean plus systematic lattice estimate of change.
for k in list(p):
 if not k.startswith('n_'):continue
 name=k[2:]
 if name.startswith('daily') or name=='regional':continue
 diff=p[name]-p.raw
 adj=diff[p.reference].groupby(p.loc[p.reference,'cell']).mean()
 p[name]=100*(diff-p.cell.map(adj))
p.to_csv('dry/weather.csv.gz',index=False)
