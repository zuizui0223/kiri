from droughtbudget import *
assert CAP==.1
s=np.zeros(26640,dtype=np.int32)
s[:168]=s[-168:]=-1
s[4000:8000]=1
w=np.ones((26640,1),bool)
for i,h in enumerate([47,48,71,72,119,120,121]):
 t=4000+300*i
 w[t:t+h]=False
w[300:305]=False
w[-170:]=False
a=events(w,s)
np.testing.assert_allclose(a[3:6],[7/3,5/3,3/3])
assert a[7]==24 and a[-1]==6
print('thresholds, trailing guard and recovery passed')
