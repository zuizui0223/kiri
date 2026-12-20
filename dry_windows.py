"""Annual VPD burden and matched cloud contrasts. Regional weather, no leaf observations."""
from pathlib import Path
import numpy as np,pandas as pd,glob
Path('results/annual').mkdir(exist_ok=True,parents=True)
with np.load('phase/context.npz') as a:
 tr,it,times,rain,hours,daily,den,oldV,oldS=[a[k] for k in 'tr it times rain hours daily den vpd sun'.split()]
files=sorted(glob.glob('post??.npz'))
assert len(files)==20
tt=np.concatenate([np.load(f)['t'] for f in files])
assert np.array_equal(tt,tr) and len(tr)==70128
assert {str(np.load(f)['ev']) for f in files}=={'evaporation'}
def data(k):
 a=np.concatenate([np.load(f)['v'+str(k)] for f in files])
 assert a.shape==(70128,17,13) and np.isfinite(a).all()
 return ((a[:,1:,1:]+a[:,:-1,1:]+a[:,1:,:-1]+a[:,:-1,:-1])/4).reshape(len(tr),192)
def sat(t):
 t=t-273.15
 return .6108*np.exp(17.27*t/(t+237.3))
T=data(0)
dew=data(1)
V=np.maximum(0,sat(T)-sat(dew))
H=100*np.minimum(1,sat(dew)/sat(T))
A=sat(dew)
assert np.allclose(V[it],oldV,atol=.0001)

use=tr.astype("datetime64[Y]").astype(int)+1970==2024
v=V[use];p=rain[use];t=tr[use].astype('datetime64[h]')
assert len(t)==8784 and p.shape==v.shape and np.isfinite(p).all()
e=pd.read_csv('input/environment.csv.gz')
ix,iy=e.block.str.split('_',expand=True).astype(int).values.T
cells=np.unique((iy-120)*12+(ix-516))
dry=(v>=1)&(p<.1)
need=t[dry[:,cells].any(axis=1)]
need=need[~np.isin(need.astype(int)%24,[0,6,18,21])]
print('new profiles',len(need),len(cells),dry[:,cells].sum(0).mean())
np.savez_compressed('conditions.npz',v=v,p=p,t=t,need=need)
