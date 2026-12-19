import pandas as pd,numpy as np,glob,os
from pathlib import Path
from kiri.mci import profile_at,bilinear_corners
os.makedirs('out',exist_ok=True)
def profiles(pattern):
 db={}
 files=sorted(glob.glob(pattern))
 index=sorted(glob.glob('era/*/index.csv'))[0]
 times=sorted(pd.read_csv(index,parse_dates=['utc']).utc.unique())
 for f in sorted(glob.glob(pattern)):
  with np.load(f) as p:
   cols={int(y*1440+x):i for i,(y,x) in enumerate(p['col'])}
   part=int(Path(f).stem[4:])
   for t,v in zip(times[part::len(files)],p['val'],strict=True):db[pd.Timestamp(t)]=(v,cols)
 return db
def contact(v,cols,d):
 ids,w=bilinear_corners(d.x.values,d.y.values)
 z=d.z.values
 den=np.zeros(len(z));num=den.copy();upper=den.copy()
 for line,weight in zip(ids,w):
  k=np.array([cols[i] for i in line])
  h,c=v[:,:,k]
  cf,below,above=profile_at(h,c,z)
  valid=~(below|above)
  den+=valid*weight
  num+=np.where(valid,cf,0)*weight
  upper+=np.max(np.where(h>z+1000,c,0),axis=0)*weight
 return np.where(den>.5,num/np.maximum(den,1e-9),np.nan),upper,den
def adjust(base,contrast,ok):
 # Neutral prior equivalent to five scenes. No station labels or fitted weights.
 good=ok&np.isfinite(contrast)
 return base*(1+np.where(good,contrast,0).sum(axis=0)/(5+good.sum(axis=0)))
