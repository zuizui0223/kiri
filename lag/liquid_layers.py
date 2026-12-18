from pathlib import Path
import numpy as np,pandas as pd
from scripts.ground_core import bilinear_corners
out=Path('liq_out');out.mkdir(exist_ok=True)
def read(name):return pd.read_csv('lag/'+name+'.csv',dtype={'STATION':str})
a=read('split_crossfit').merge(read('ext_train_coords'),validate='1:1')
b=read('wet_sites')
assert len(a)==47 and len(b)==113
def calc(h,c,t,q,z):
 # Ascending model levels, height relative to station.
 h=h-z
 under=h[0]>0
 x=max(h[0],0)
 liquid=max(0,np.interp(x,h,q)*1e6)
 inv=np.interp(x+np.arange(0,1501,50),h,t)
 warming=np.max(inv-np.minimum.accumulate(inv))
 g=np.arange(np.ceil(h[0]/10)*10,min(6000,h[-1]),10)
 cloud=np.interp(g,h,c)>=.1
 if not cloud.any():return [0,0,0,0,0,0,0,warming,under]
 starts=np.flatnonzero(np.diff(np.r_[0,cloud,0])==1)
 ends=np.flatnonzero(np.diff(np.r_[0,cloud,0])==-1)
 l=g[starts]-5;u=g[ends-1]+5
 j=np.argmin(np.maximum(l,-u));base,top=l[j],u[j]
 contact=float(base<=0<=top and not under)
 gap=max(0,base,-top)
 thick=top-base
 near=np.exp(-gap/150)
 pos=np.clip(-base/thick,0,1)
 return [contact,near,near*min(thick/1000,2),contact*pos,contact*liquid/(liquid+10),near*float(base>0),near*float(top<0),warming,under]
names='hit near depth position liquid above below inversion under'.split()
events=[]
for year,s in [(2023,a),(2024,b)]:
 ids,w=bilinear_corners(s.lon,s.lat)
 files=sorted(Path('inputs').glob('p%d*.npz'%year))
 assert len(files)>=90,len(files)
 for f in files:
  with np.load(f) as r:
   idx=np.searchsorted(r['ids'],ids)
   assert np.array_equal(r['ids'][idx],ids)
   V=np.concatenate([r['h'][None],r['c'][None],r['v']])[:,::-1]
  assert np.isfinite(V).all() and (np.diff(V[0],axis=0)>0).all()
  X=np.array([[calc(*V[:,:,idx[k,i]],z) for i,z in enumerate(s.z)] for k in range(4)])
  frame=pd.DataFrame((X*w[:,:,None]).sum(0),columns=names)
  frame['STATION']=s.STATION.values;frame['time']=f.stem[1:]
  events.append(frame)
e=pd.concat(events,ignore_index=True)
e.to_csv(out/'layers.csv.gz',index=False)
e['month']=e.time.str[4:6];e['hour']=e.time.str[8:]
m=e.groupby(['STATION','month','hour'])[names].mean().reset_index()
m['weight']=m.hour.map({'09':1,'12':2,'18':1})
assert m.weight.notna().all()
m[names]=m[names].mul(m.weight,axis=0)
v=m.groupby(['STATION','month']).sum(numeric_only=True)
v=v[names].div(v.weight,axis=0).groupby(level=0).mean()
s=pd.concat([a,b],ignore_index=True).merge(v,on='STATION',validate='1:1')
assert len(s)==160
s.to_csv(out/'features.csv',index=False)
print(e.time.nunique(),s.groupby('region')[names].mean())
