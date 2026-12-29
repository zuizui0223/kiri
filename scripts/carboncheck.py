from carbonbudget import *
assert CAP==.1
t=np.full(96,20.)
s=np.zeros(96,dtype='i')
w=np.ones((96,1),bool)
x=carbon(w,s,np.full(96,32.55),t,t)
np.testing.assert_allclose(x[:3],np.array([.9*.95,.9*.95-.05,.05])*96*3600*12.011e-6/3)
assert carbon(w,s,t*0,t,t)[1]<0
w[:48]=False
y=carbon(w,s,t,t,t)
assert 0<y[7]<y[0]<y[5]<y[3] and y[-1]<y[1]
assert len(keys+audit)==len(y)+2
print('saturation, respiration, recovery, units passed')