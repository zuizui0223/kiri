import numpy as np,pandas as pd
from drybudget import metrics,annual,windows,films
w=np.ones((401,1,1),bool)
w[:4]=False
w[10:20]=False;w[26:28]=False;w[35:40]=False
v=metrics(w,2,37)
assert v['maxDry']==10 and np.isclose(v['rate'],3*720/35)
assert np.isclose(v['recover'],17/3) and v['trunc']==0
w[35:]=False
v=metrics(w,2,37)
assert np.isclose(v['recover'],180/3) and np.isclose(v['trunc'],1/3)
# Previous 48 h mean with capacity 0.1 must be unchanged.
from leafbalance import exposure
df=pd.DataFrame(dict(lat=[34],lon=[131],cover=[.7],**{'h'+str(i):[0.] for i in range(32)}))
t=pd.DatetimeIndex([a+pd.Timedelta(hours=h) for a in [pd.Timestamp('2019-01-22 06:00'),pd.Timestamp('2019-08-05 06:00')] for h in range(48)])
q=np.zeros((2,48,5,1));q[:,:,0]=293.;q[:,:,1]=290.;q[:,:,4]=380*3600;q[:,12,2]=.0005
p=np.ones((2,1))*.5
r=exposure(df,q,t,p)
s=windows(df,q,t,p)
for j in '01':assert np.isclose(r['small'+j],s['ref'+j])
yr=annual(df,np.tile(q,(95,1,1,1)).reshape(380,24,5,1),pd.date_range('2023-10-25',periods=9120,freq='h'),np.ones((380,1))*.5)
assert np.isfinite(yr.values).all()
print('PASS',yr)
