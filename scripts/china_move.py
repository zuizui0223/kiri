from pathlib import Path
import sys,numpy as np,pandas as pd
from china_grid import area
sj=area()
import slope_v12_full as v12,slope_v13 as v13,slope_v131 as v131,gk2a as g,gk2a_hourly as gh
q=np.load('p/px.npz')
G=v12.geo();M=v13.Mover(G,q);L=g.Look(q);O=v12.offsets();of=g.offs()
lim=np.maximum(4000,G['z']+2000)
slot=int(sys.argv[1])
files=sorted(p for p in Path('sat').rglob('*.npz') if int(p.stem.split('_')[0])%4==slot)
assert len(files)>=90
P=len(G['z']);N=len(files)
print('slot',slot,P,N)
A=np.empty((N,P),'u1');B=np.empty_like(A);H=np.zeros_like(A,bool)
C=np.empty_like(A);E=np.empty_like(A) if slot==1 else None
months=[];times=[];heights=[]
for i,f in enumerate(files):
    with np.load(f) as v:
        t=pd.Timestamp(str(v['t']));times.append(t);months.append((t+pd.Timedelta(hours=9)).month)
        A[i],B[i],C[i]=v['a'],v['p'],v['ga']
        if slot==1:E[i]=v['gb']
        a,b=O[(f'{t:%Y-%m}',9,[23,1,3,6][slot])]
        r,c=v['rc'];hh=v['hh']
        H[i]=v131.flag(hh,G['R']+a-r,G['C']+b-c,lim)
        heights.append((hh,r,c))
mon=np.array(months)
def cls(x,h):
    return sj.classify(x,h,np.zeros(N,int),mon,np.ones(N,bool))
Y=cls(A,H);Y2=cls(B,H)
V=cls(C,np.zeros_like(H))
if slot==1:W=cls(E,np.zeros_like(H))
print('classified',np.mean(Y<255),np.mean(V<255))
for i,t in enumerate(times):
    hh,r,c=heights[i]
    h8=hh[np.ix_(np.clip(np.arange(M.r0,M.r1)-r,0,hh.shape[0]-1),np.clip(np.arange(M.c0,M.c1)-c,0,hh.shape[1]-1))]
    ix,z=M.index(M.field(h8),O[(f'{t:%Y-%m}',9,[23,1,3,6][slot])],0)
    Y[i]=M.apply(Y[i],np.where(Y2[i]>=2,Y[i],Y2[i]),ix)
    xx=L.index(z,of(f'{t:%Y-%m}',23 if t.hour==0 else 1))
    V[i]=gh.seen(V[i],xx,H[i])
    if slot==1:W[i]=gh.seen(W[i],xx,H[i])
    if i%25==0:print('moved',i)
def counts(y,mask):
    return np.stack([mask(y[mon==m]).sum(0).astype('u1') for m in range(5,11)])
def freq(y):
    k=counts(y,lambda x:x==1);n=counts(y,lambda x:x<255)
    return np.where((n>=15).all(0),(k/np.maximum(n,1)).mean(0),np.nan).astype('f4')
K=counts(Y,lambda x:x==1);Q=counts(Y,lambda x:x<255);Hid=counts(Y,lambda x:x==2);snow=counts(Y,lambda x:x==3)
gk=freq(V)
if slot==1:gk=(gk+freq(W))/2
print('coverage',np.isfinite(gk).mean(),np.isfinite(freq(Y)).mean(),np.bincount(mon))
Path('out').mkdir(exist_ok=True)
np.savez_compressed(f'out/slot{slot}.npz',K=K,Q=Q,H=Hid,S=snow,gk=gk,ahi=freq(Y),times=np.array(list(map(str,times))))
