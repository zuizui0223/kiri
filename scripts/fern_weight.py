"""Time-matched pixel anomalies. No fern labels used in constructing the layer."""
import glob,numpy as np,pandas as pd,rasterio as rio
from rasterio.merge import merge
from pyproj import Transformer
from pathlib import Path
Path('contact').mkdir(exist_ok=True)
files=sorted(glob.glob('profile*.npz'))
assert len(files)==12
times=np.concatenate([np.load(f)['t'] for f in files])
order=times.argsort()
times=times[order]
assert len(times)==len(np.unique(times))
profiles=np.concatenate([np.load(f)['data'] for f in files])[order]
print('hours',len(times),times[[0,-1]],profiles.shape)
# Convert to 10 m altitude bins before horizontal interpolation.
# Unsupported levels remain missing, including levels below the lowest model centre.
axis=np.arange(0,3610,10)
cube=np.empty((len(times),221,len(axis)),dtype='f4')
for dst,src in zip(cube,profiles):
 for v,z,f in zip(dst,src[0].reshape(-1,38),src[1].reshape(-1,38)):
  v[:]=np.interp(axis,z[::-1],f[::-1],left=np.nan,right=np.nan)
del profiles
dem,trans=merge(sorted(glob.glob('Copernicus*.tif')))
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
 rows,cols=keys//15000,keys%15000
 lon,lat=transform.transform(498010+20*cols,3769990-20*rows)
 rr,cc=rio.transform.rowcol(trans,lon,lat)
 z=dem[0,np.clip(rr,0,dem.shape[1]-1),np.clip(cc,0,dem.shape[2]-1)]
 alt=np.rint(np.clip(z,0,2000)/10).astype(int)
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
 def weight(offset):
  num=np.zeros_like(cloud);den=np.zeros_like(cloud)
  for k,w in [(0,(1-u)*(1-v)),(1,u*(1-v)),(13,(1-u)*v),(14,u*v)]:
   f=cube[ti[:,None],grid+k,alt+offset]
   good=np.isfinite(f)
   num+=np.where(good,f,0)*w.astype('f4')
   den+=good*w.astype('f4')
  return num/np.maximum(den,1e-10),den>0
 low,ok=weight(0)
 upper,ok2=weight(150)
 available=valid&(den[ti[:,None],cell]>=5)
 diff=cloud-daily[ti[:,None],cell]
 for k,w in [('daily',available),('daily_low',available*low)]:
  mass=w.sum(0)
  out[k]=100*np.divide((diff*w).sum(0),mass,out=np.full(len(keys),np.nan),where=mass>0)
 # Negative control preserves the within-month weight distribution before masking.
 perm=np.arange(len(t))
 mo=t.astype('datetime64[M]').astype(int)%12
 for m in range(12):
  idx=np.flatnonzero(mo==m)
  perm[idx]=np.roll(idx,len(idx)//2)
 out['support']=(valid&ok).sum(0)/count
 for name,w in [('contact',low),('upper',upper),('shift',low[perm])]:
  w=w*valid
  mass=w.sum(0,dtype=float)
  y=(w*cloud).sum(0,dtype=float)
  out[name]=np.divide(y,mass,out=np.full(len(keys),np.nan),where=mass>0)
  if name=='contact':
   out['mean_w']=mass/count
   out['joint']=y/count
   out['ess']=mass**2/np.maximum((w*w).sum(0),1e-10)
   out['supported_raw']=np.where(out['support']>0,(cloud*ok).sum(0)/np.maximum((valid&ok).sum(0),1),np.nan)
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
print('pixels',len(p),p.reference.sum(),p.groupby('reference').support.mean())
# Preserve the full 20 m unweighted reference mean using a paired difference estimator.
print('unsupported reference',((p.support==0)&p.reference).sum())
for name in ['contact','upper','shift','joint','supported_raw']:
 diff=p[name]-p.raw
 adj=diff[p.reference].groupby(p.loc[p.reference,'cell']).mean()
 p[name]=100*(diff-p.cell.map(adj))
p.to_csv('contact/weights.csv.gz',index=False)
