"""Hourly finite water storage scenarios at Kyushu fern sites. No occurrence responses."""
from pathlib import Path
import numpy as np,pandas as pd
out=Path('exposure')
out.mkdir(exist_ok=True)
e=pd.read_csv('input/environment.csv.gz')
e=e[(e.z>=100)&(e.relief>=300)&e.fixed.notna()].copy()
f=np.load('met/conditions.npz')
t,v,p=f['t'],f['v'],f['p']
assert np.all(np.diff(t)==np.timedelta64(1,'h')) and len(t)==8784
# Retain the original calendar index. A dry spell never bridges unobserved hours.
data={}
for file in sorted(Path('met').glob('*.npz')):
 if not file.stem.startswith(('profile','extra','fill')):continue
 with np.load(file) as a:
    assert np.array_equal(a['levels'][-29:],np.arange(109,138))
    assert np.array_equal(a['lat'][4:21],np.arange(30,34.01,.25))
    assert np.array_equal(a['lon'][4:17],np.arange(129,132.01,.25))
    for time,arr in zip(a['t'],a['data'],strict=True):
        j=int(np.searchsorted(t,time))
        assert time==t[j] and j not in data
        data[j]=arr[:,4:21,4:17,-29:][:,:,:,::-1].copy()
assert len(data)==8784
ids=np.array(sorted(data))
lookup=np.full(len(t),-1)
lookup[ids]=np.arange(len(ids))
cube=np.stack([data[j] for j in ids])
del data

from numba import njit
def avg(field):
 return ((field[:,1:,1:]+field[:,:-1,1:]+field[:,1:,:-1]+field[:,:-1,:-1])/4).reshape(len(t),192).astype(float)
def series(pattern,wind):
 files=sorted(Path('met').glob(pattern))
 assert len(files)==(16 if wind else 20)
 times=[];values=[]
 for file in files:
    with np.load(file) as ar:
        select=np.isin(ar['t'],t)
        if not select.any():continue
        times.append(ar['t'][select])
        values.append(np.hypot(ar['v0'][select],ar['v1'][select]) if wind else ar['v2'][select])
 assert np.array_equal(np.concatenate(times),t)
 z=avg(np.concatenate(values))
 assert np.isfinite(z).all()
 return np.maximum(z,0)
U=series('wind??.npz',True)
S=series('post??.npz',False)
assert U.max()<100 and 1e6<S.max()<6e6
@njit
def simulate(rain,wind,solar,vpd,cloud,capacity,eff,scale):
 store=0.;overflow=0.;evap=0.;supply=0.;fog=0.
 hours=0;gap=0;longest=0;hits=0;load=0.
 for k in range(len(rain)):
    f=eff*wind[k]*cloud[k]
    q=.2*max(0.,rain[k])+f
    fog+=f
    supply+=q
    demand=scale*(.15*solar[k]/2450000.+(.03+.02*np.sqrt(wind[k]))*vpd[k])
    loss=min(store+q,demand)
    evap+=loss
    store+=q-loss
    overflow+=max(0.,store-capacity)
    store=min(capacity,store)
    if store>=.1*capacity:
        hours+=1
        if gap>=3:hits+=1
        gap=0
    else:
        gap+=1
        longest=max(longest,gap)
        load+=vpd[k]
 assert abs(supply-store-evap-overflow)<1e-5
 return hours,hits,longest,load,fog
zero=np.zeros(12)
one=np.ones(12)
assert simulate(zero,one,zero,one,zero,.2,.036,1)[:3]==(0,0,12)
assert simulate(zero,one,zero,zero,one,.2,.036,1)[:3]==(12,0,0)
specs={'main':(.2,.036,1),'weak':(.2,.009,1),'strong':(.2,.144,1),'small':(.05,.036,1),'large':(.5,.036,1),'shade':(.2,.036,.5),'exposed':(.2,.036,2)}
rows=[]
for block,sites in e.groupby('block'):
 x,y=map(int,block.split('_'))
 i,j=y-120,x-516
 cell=i*12+j
 args=[np.ascontiguousarray(g[:,cell],dtype=float) for g in (p,U,S,v)]
 h,c=cube[:,:,i:i+2,j:j+2,:].transpose(1,0,2,3,4).reshape(2,len(t)*4,29)
 assert np.all(np.diff(h,axis=1)>0) and h[:,-1].min()>sites.z.max()
 ix=np.arange(len(h))
 for r in sites.itertuples():
    k=np.clip((h<r.z).sum(axis=1),1,28)
    w=np.clip((r.z-h[ix,k-1])/(h[ix,k]-h[ix,k-1]),0,1)
    cloud=((1-w)*c[ix,k-1]+w*c[ix,k]).reshape(-1,4).mean(1)


    for spec,(cap,eff,scale) in specs.items():
        if r.location=='center' and spec!='main':continue
        base=simulate(*args,cloud,cap,0.,scale)
        fog=simulate(*args,cloud,cap,eff,scale)
        assert fog[0]>=base[0] and fog[2]<=base[2] and fog[3]<=base[3]+1e-6
        rows.append([r.unit,r.location,spec,(r.z<h[:,0]).mean(),*base[:4],*fog,fog[0]-base[0],base[2]-fog[2],base[3]-fog[3]])
b=pd.DataFrame(rows,columns='unit location spec below rainhours rainhits rainmax rainload hours hits longest load deposit extra cut saved'.split())
print(b.groupby('spec').mean(numeric_only=True))
b.to_csv(out/'leaf.csv.gz',index=False)
