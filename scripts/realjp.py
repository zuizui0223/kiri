"""Japan RealFog v1.0: apply the stage 5 shift before spatial and temporal averaging."""
from fog6map import *
OFFSET=.755
def shift(p):
 q=np.clip(p,1e-6,1-1e-6)
 return 1/(1+np.exp(-(np.log(q/(1-q))+OFFSET)))

def project(G,M,part):
 X,T=data(part,'box')
 totals=np.zeros((2,6,len(G)),dtype='f')
 raw=np.zeros_like(totals)
 n=np.zeros((2,6),int)
 for t in T:n[season(t),hours.index(t.hour)]+=1
 for start in range(0,len(G),45000):
  d=G.iloc[start:start+45000]
  y,x=(X['la'][0]-d.la.values)*4,(d.lo.values-X['lo'][0])*4
  i,j=np.floor(y).astype(int),np.floor(x).astype(int)
  assert i.min()>=0 and j.min()>=0 and i.max()+1<len(X['la']) and j.max()+1<len(X['lo'])
  a,b=y-i,x-j
  I=np.concatenate([i,i,i+1,i+1]);J=np.concatenate([j,j+1,j,j+1])
  weights=np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b])
  z=np.tile(d.z.values,4)
  terrain=np.tile(d[TER].values,(4,1))
  Q=np.tile(d[['k'+str(h) for h in range(18)]].values,(4,1))
  for k,t in enumerate(T):
   met={v:(u[k][:,I,J].T if u.ndim==4 else u[k][I,J]) for v,u in X.items() if v.startswith('e_')}
   f=pd.DataFrame(era(met,z))
   f[TER]=terrain
   f['lift'],f['rise']=wind(f.u.values,f.v.values,Q[:,:16],Q[:,16],Q[:,17],z)
   P=ens(M,f).reshape(4,-1)
   assert np.isfinite(P).all() and P.min()>=0 and P.max()<=1
   raw[season(t),hours.index(t.hour),start:start+len(d)]+=(weights*P).sum(0)
   p=(weights*shift(P)).sum(0)
   assert np.isfinite(p).all()
   totals[season(t),hours.index(t.hour),start:start+len(d)]+=p
  print('computed',part,start+len(d),'of',len(G),flush=True)
 return totals,n,raw

if __name__=='__main__':
 import os
 k=int(sys.argv[1])
 g=pd.read_pickle('land/jp.pkl')
 assert len(g)==1532282
 s,n,raw=project(g,load(),k)
 assert n.sum()==60 and (s>=raw-1e-5).all()
 np.savez_compressed(out/f'sum{k}.npz',s=s,n=n,raw=raw,offset=OFFSET,source=os.environ['GITHUB_SHA'])
