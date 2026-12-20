"""No-contact contrasts and rain-free spells at Kyushu fern sites. No occurrence responses."""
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
def lengths(k):
 edges=np.flatnonzero(np.diff(np.r_[False,k,False]))
 return edges[1::2]-edges[::2]
def runs(index):
 return np.diff(np.r_[0,np.flatnonzero(np.diff(index)>1)+1,len(index)]) if len(index) else np.array([0])
assert np.array_equal(runs(np.array([0,1,2,4,7,8])),[3,1,2])

# Match meteorology once per ERA5 cell, then remove controls in cloud at each elevation.
files=sorted(Path('met').glob('post??.npz'))
assert len(files)==20
temp=[]
for file in files:
 with np.load(file) as ar:
    select=np.isin(ar['t'],t)
    if select.any():temp.append(ar['v0'][select])
T=np.concatenate(temp)
T=((T[:,1:,1:]+T[:,:-1,1:]+T[:,1:,:-1]+T[:,:-1,:-1])/4).reshape(len(t),192)
def analogues(V,T,dry):
 u=np.arange(len(t))[:,None]
 q=u+24*np.r_[np.arange(-30,0),np.arange(1,31)]
 ok=(q>=3)&(q<len(t))&(u>=3)
 q=q.clip(3,len(t)-1)
 ok &= dry[q] & (dry[q-1]==dry[u-1])
 cost=np.zeros(q.shape)
 for a,lag,width in [(V,1,.20),(V,3,.30),(T,1,3.)]:
    diff=(a[q-lag]-a[u-lag])/width
    ok &= abs(diff)<=1
    cost+=diff**2
 order=np.argsort(np.where(ok,cost,np.inf),axis=1)
 return np.take_along_axis(np.where(ok,q,-1),order,axis=1)
def contrast(cf,events):
 if not len(events):return 0,0,0
 cand=matches[events]
 ok=(cand>=0)&(cf[cand]<.01)
 ok &= ok.cumsum(axis=1)<=5
 n=ok.sum(axis=1)
 # Average tendency from up to five control hours, minimum three.
 tendency=((V[cand]-V[cand-1])*ok).sum(axis=1)/np.maximum(n,1)
 delta=(np.maximum(0,V[events-1]+tendency)-V[events])[n>=3]
 return len(delta),delta.sum(),delta.clip(min=0).sum()
rows=[]
for block,sites in e.groupby('block'):
 x,y=map(int,block.split('_'))
 i,j=y-120,x-516
 cell=i*12+j
 V=v[:,cell].astype(float)
 dry=p[:,cell]<.1
 matches=analogues(V,T[:,cell],dry)
 h,c=cube[:,:,i:i+2,j:j+2,:].transpose(1,0,2,3,4).reshape(2,len(t)*4,29)
 assert np.all(np.diff(h,axis=1)>0) and h[:,-1].min()>sites.z.max()
 ix=np.arange(len(h))
 rainmax=lengths(dry).max()
 observed=V[dry].sum()
 for r in sites.itertuples():
    k=np.clip((h<r.z).sum(axis=1),1,28)
    w=np.clip((r.z-h[ix,k-1])/(h[ix,k]-h[ix,k-1]),0,1)
    cloud=((1-w)*c[ix,k-1]+w*c[ix,k]).reshape(-1,4).mean(1)

    for spec,threshold in [('main',.1),('dense',.5)]:
        wet=dry & (cloud>=threshold)
        n,net,gross=contrast(cloud,np.flatnonzero(wet))
        uncovered=dry & ~wet
        long=lengths(uncovered)
        # A rewetting onset needs at least 3 completed rain-free & contact-free hours.
        def starts(m):
            return np.count_nonzero(wet[m:] & (np.convolve(uncovered.astype(int),np.ones(m,dtype=int),'valid')[:-1]==m))
        rows.append([r.unit,r.location,spec,observed,observed+net,net,gross,dry.sum(),wet.sum(),n,rainmax,long.max(initial=0),*[starts(k)*1000/dry.sum() for k in [1,3,6]],(r.z<h[:,0]).mean()])
z=pd.DataFrame(rows,columns='unit location spec observed potential avoided gross dry wet matched rainmax longest rewet1 rewet rewet6 below'.split())
assert (z.longest<=z.rainmax).all() and (z.matched<=z.wet).all()
print(z.groupby('spec').mean(numeric_only=True))
z.to_csv(out/'counter.csv.gz',index=False)
