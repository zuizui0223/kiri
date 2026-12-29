from wetlightbudget import *
assert CAP==.1
w=np.ones((720,1),bool)
s=np.zeros(720,dtype='i')
s[:168]=s[-168:]=-1
t=240+18
w[t-48:t]=False
j=264+6
temp=np.ones(720)
q=np.zeros(720)
q[j:j+7]=100
def test():
 return overlap(w,s,temp,temp,q,temp)[0]
np.testing.assert_allclose(test()[:5],[7,2.52,0,0,1])
w[j+2]=False
np.testing.assert_allclose(test()[:5],[2,.72,1,1,1])
w[j-1]=False
np.testing.assert_allclose(test()[:5],[0,0,1,1,0])
print('next morning, re-drying, exclusion of later wet hours and units passed')
