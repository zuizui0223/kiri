import numpy as np,pandas as pd
from events import fields,longest,sustained,metrics
d=pd.read_csv('shared/local.csv.gz')
t,f=fields('07_0.npz',d)
a=np.load('july.npz')
for i,k in enumerate(['cf','vpd','sub']):
    np.testing.assert_allclose(f[:,:,i],a[k][:93],atol=1e-8)
runs=np.array([[1]*6+[0]+[1]*7,[1]*5+[0]*4+[1]*5,[1]*14]).T
assert list(longest(runs))==[7,5,14] and list(sustained(runs))==[13,0,14]
v=np.ones((744,2))*.8
c=np.zeros_like(v)
v[100:104,0]=0
c[100:104,0]=1
c[:,1]=1
m=metrics(v,c,c*0)
assert m.mean_peak05.tolist()==[104,0] and m.near_hours05.tolist()==[4,0]
assert m.supported[1]==0 and m.delta[1]==0
print('July interpolation and run checks passed')
