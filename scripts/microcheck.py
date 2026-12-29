from microbudget import *
from drybudget import annual
# No wind, storage or humidity adjustment must reproduce the frozen annual code.
t=pd.date_range('2023-10-25',periods=9120,freq='h')
f=pd.DataFrame([dict(lat=34,lon=135,cover=.6,stream=.7,seep=.1,slope=.4,**{'h'+str(i):.2 for i in range(32)})])
x=np.zeros((380,24,7,1))
x[:,:,0]=290
x[:,:,1]=286
x[::3,3,2]=.001
x[:,9:17,3]=2100000
x[:,:,4]=350*3600
x[:,:,5]=3
p=np.full((380,1),.42)
v=annual(f,x,t,p)
r,net,d,vpd,temp=fluxes(f,x,t)
lat=(d*net+12*vpd)/(d+.066)
ev=np.maximum(lat,0)*3600/2450000
dew=np.maximum(-lat,0)*3600/2450000*(temp+(net-lat)/12>0)
rng=np.random.default_rng(20261229)
u=rng.permuted((np.arange(32)+rng.random((380,32)))/32,axis=1)
s=t.month.isin(range(5,11)).astype('i')
s[:168]=-1
s[-168:]=-1
q=budget(r.ravel(),dew.ravel(),ev.ravel(),temp.ravel(),p[:,0],u,s,np.zeros(3))
np.testing.assert_allclose(q,v[['lwd0','lwd1']].values[0])
assert CAP==.1
print('annual agreement',q)
