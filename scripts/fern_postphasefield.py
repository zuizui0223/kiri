"""Compute cloud frequencies within ERA5-defined meteorological subsets."""
import glob,numpy as np,pandas as pd
from pyproj import Transformer
from pathlib import Path
Path('phase').mkdir(exist_ok=True)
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
masks={'norain':hours>=1,'dry6':hours>=6}
for lo,hi in [(0,6),(6,12),(12,24),(24,48)]:
 masks[f'early{hi}']=(hours>0)&(hours<=hi)&(last[it]>=0)
 masks[f'band{hi}']=(hours>lo)&(hours<=hi)&(last[it]>=0)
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
  if k.startswith('early'):
   mean('daily_'+k,centered,active&daily_ok)
 mean('daily',centered,valid&daily_ok)
 for k,m in masks.items():
  sub(k,m[ti[:,None],cell])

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
p.to_csv('phase/weather.csv.gz',index=False)

np.savez_compressed('phase/context.npz',daily=daily,den=den,times=times,rain=rain,tr=tr,hours=hours,it=it,vpd=vpd,sun=sun)
