from learn import *
A=load('y2012')
m,sd,trees,lin,nets=fit(A)
assert open('choice.txt').read().strip()=='trees'
grid=load('grid')
keys=sorted(grid)
z=np.array([F[s][0,0] for s in A])
print('height range',z.min(),z.max())
days=np.tile([31,28,31,30,31,30,31,31,30,31,30,31],2)
out={}
for j in range(0,len(keys),1024):
 batch=keys[j:j+1024]
 a=np.vstack([grid[k] for k in batch])
 p=trees.predict(((a-m)/sd).clip(-4,4)).clip(1e-5,1-1e-5).reshape(-1,24)
 for k,v in zip(batch,p):
    out[k]=[np.average(v,weights=days),np.average(v[12:],weights=days[12:]),float(z.min()<=grid[k][0,0]<=z.max())]
print(len(out),np.mean(list(out.values()),axis=0))
pickle.dump(out,open('projected.pkl','wb'))
