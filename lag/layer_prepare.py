from pathlib import Path
import numpy as np,pandas as pd,base64,zlib
root=Path('thermo')
a,b=pd.read_csv(root/'ab.csv').iloc[90:138,1:3].astype(float).values.T
d=pd.read_csv(root/'joined.csv')
cols='id utc date vis rh rain z hour era0 era250 era500 era1000 below RH LCL RH500 lapse lapse1 wide wnear whigh top local near high gap cth rainwater'.split()
assert not d.duplicated(['id','utc']).any()
# Regrid each of the four columns to station-relative heights before combining.
grid=np.arange(-2000,6501,100)
profiles=np.zeros((len(d),3,len(grid)),dtype='u1')
for t,g in d.groupby('utc'):
 k=pd.Timestamp(t).strftime('E%Y%m%d%H.npz')
 v=np.load(root/'matched'/k);e=np.load(root/'heights'/k)
 assert np.array_equal(v['ids'],e['ids'])
 H,C=e['v'];H=H/9.80665;T,Q,R=v['v']
 half=a[:,None]+b[:,None]*v['ps']
 P=(half[:-1]+half[1:])/200
 for j,r in g.iterrows():
  x,y=4*r.lon,4*(r.lat+90)
  ix=np.searchsorted(v['ids'],[int(y+dy)*1440+int(x+dx) for dy in (0,1) for dx in (0,1)])
  w=np.outer([1-y%1,y%1],[1-x%1,x%1]).ravel()
  z=grid+r.z
  def at(var):
   return np.stack([np.interp(z,H[::-1,i],var[::-1,i]) for i in ix])
  assert abs((w@at(C))[20]-r.era0)<.0001
  valid=(z>=H[-1,ix,None])&(z<=H[0,ix,None])
  support=w@valid
  def avg(var):return ((w[:,None]*valid)*at(var)).sum(0)/np.maximum(1e-9,support)
  temp=avg(T)-273.15;q=avg(Q);p=avg(P)
  rh=100*p*q/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5)))
  profiles[j]=np.rint(np.stack([rh.clip(0,120),avg(C).clip(0,1)*200,support*100])).astype('u1')
def save(name,raw):
 s=base64.b64encode(zlib.compress(raw,9)).decode()
 for i in range(2):Path('lag/layer_'+name+str(i)+'.txt').write_text(s[i::2]+'\n')
save('data',d[cols].to_csv(index=False,float_format='%.10g').encode())
save('profiles',profiles.tobytes())
print('records',len(d),'support',np.unique(profiles[:,2,20],return_counts=True))
