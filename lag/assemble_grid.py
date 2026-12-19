import pandas as pd,numpy as np
from pathlib import Path
p=Path('pieces')
s=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str})
for yr,b in s.groupby('year'):
 t=pd.date_range(str(yr),str(yr+1),freq='h',inclusive='left')
 start=int(t[0].timestamp()/3600)
 keys=b.STATION.tolist()
 def grid(var):
  f=next(p.glob(var+'_*.npz'))
  with np.load(f) as d:N=len(d[d.files[0]])
  arrays=[]
  for k in range(start//N,(start+len(t)-1)//N+1):
   with np.load(p/f'{var}_{k}.npz') as data:arrays.append(np.stack([data[key] for key in keys]))
  X=np.concatenate(arrays,axis=1)[:,start%N:start%N+len(t)]
  assert X.shape==(len(keys),len(t)) and np.isfinite(X).all()
  print(var,X.min(),X.mean(),X.max())
  return X
 temp=grid('temperature_2m');dew=grid('dew_point_2m')
 rh=100*np.exp(17.67*(dew/(243.5+dew)-temp/(243.5+temp))).clip(0,1)
 wind=np.hypot(grid('wind_u_component_10m'),grid('wind_v_component_10m'))
 cloud=grid('cloud_cover_low')
 assert cloud.max()>50 and cloud.max()<=101 and temp.max()<70
 vals=np.stack([rh,cloud,wind,temp,dew],axis=1)
 np.savez_compressed(f'source/weather{yr}.npz',**dict(zip(keys,vals)))
