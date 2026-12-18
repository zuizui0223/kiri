from pathlib import Path
import numpy as np,pandas as pd
from scripts.ground_core import bilinear_corners
out=Path('inv_out');out.mkdir(exist_ok=True)
def read(name):return pd.read_csv('lag/'+name+'.csv',dtype={'STATION':str})
a=read('split_crossfit').merge(read('ext_train_coords'),validate='1:1')
b=read('wet_sites')
assert len(a)==47 and len(b)==113
names='strength lowInv highInv underInv capped separated censored strongCap validInv'.split()
def runs(mask):
 d=np.diff(np.r_[0,mask,0]);return np.flatnonzero(d==1),np.flatnonzero(d==-1)
def calc(h,c,t,q,z):
 h=h-z
 # Strongest continuous warming segment above the lowest observable level.
 x=max(0,h[0])
 grid=x+np.arange(0,1501,50)
 temp=np.interp(grid,h,t)
 i,j=runs(np.diff(temp)>0)
 if not len(i):return np.zeros(len(names))
 k=np.argmax(temp[j]-temp[i])
 gain=temp[j[k]]-temp[i[k]]
 if gain<1:return np.zeros(len(names))
 bottom=grid[i[k]]
 weight=min(gain,6)/3
 u=h[0]>0
 g=np.arange(np.ceil(h[0]/10)*10,min(6000,h[-1]),10)
 l,r=runs(np.interp(g,h,c)>=.10)
 cap=sep=censored=0.
 if len(l):
  L=g[l]-5;R=g[r-1]+5
  idx=np.argmin(np.maximum(L,-R))
  base,top=L[idx],R[idx]
  censored=float(l[idx]==0)
  # Cloud cap close to inversion base, cloud reaches station or floats above.
  if base<=bottom+100:
   aligned=np.exp(-abs(top-bottom)/200)
   cap=weight*aligned*float(base<=0<=top and not u)
   sep=weight*aligned*float(base>0 and not censored)
 return [weight,weight*np.exp(-bottom/300),weight*float(bottom>=500),weight*u,cap,sep,censored,cap*float(gain>=2),weight*float(not u)]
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
