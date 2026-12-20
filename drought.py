"""Annual high-VPD/no-rain runs at Kyushu fern sites. No occurrence responses."""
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
 if not file.stem.startswith(('profile','extra')):continue
 with np.load(file) as a:
    assert np.array_equal(a['levels'][-29:],np.arange(109,138))
    assert np.array_equal(a['lat'][4:21],np.arange(30,34.01,.25))
    assert np.array_equal(a['lon'][4:17],np.arange(129,132.01,.25))
    for time,arr in zip(a['t'],a['data'],strict=True):
        j=int(np.searchsorted(t,time))
        assert time==t[j] and j not in data
        data[j]=arr[:,4:21,4:17,-29:][:,:,:,::-1].copy()
assert len(data)==1464+len(f['need'])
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
def quantify(idx,cf,threshold):
 dry=runs(idx)
 remain=runs(idx[cf<threshold])
 n=len(idx)
 # Mean uninterrupted episode length experienced by a randomly chosen initial
 # dry hour, with cloud-immersed hours assigned zero. Same denominator.
 dur=dry@dry/n
 saved=dur-remain@remain/n
 assert -1e-7<=saved<=dur+1e-7
 return [n,dur,dry.max(),cf.mean(),(cf>=threshold).mean(),saved,dry.max()-remain.max(),(cf>=threshold).sum()]
cols='hours duration longest frequency contact shortened maxcut wet_hours'.split()
rows=[]
for block,sites in e.groupby('block'):
 x,y=map(int,block.split('_'))
 i,j=y-120,x-516
 cell=i*12+j
 dry=(v[:,cell]>=1)&(p[:,cell]<.1)
 idx=np.flatnonzero(dry)
 assert len(idx)>0 and (lookup[idx]>=0).all()
 assert np.array_equal(lengths(dry),runs(idx))
 h,c=cube[lookup[idx],:,i:i+2,j:j+2,:].transpose(1,0,2,3,4).reshape(2,len(idx)*4,29)
 assert np.all(np.diff(h,axis=1)>0) and h[:,-1].min()>sites.z.max()
 ix=np.arange(len(h))
 for r in sites.itertuples():
    k=np.clip((h<r.z).sum(axis=1),1,28)
    w=np.clip((r.z-h[ix,k-1])/(h[ix,k]-h[ix,k-1]),0,1)
    cloud=((1-w)*c[ix,k-1]+w*c[ix,k]).reshape(-1,4).mean(1)
    use=np.arange(len(idx))
    for spec,mask,threshold in [('main',use,.10),('dense',use,.50),('higher',np.flatnonzero(v[idx,cell]>=1.25),.10),('zero',np.flatnonzero(p[idx,cell]<.01),.10)]:
        if not len(mask):continue
        rows.append([r.unit,r.location,block,spec,(r.z<h[:,0]).mean(),*quantify(idx[mask],cloud[mask],threshold)])
z=pd.DataFrame(rows,columns=['unit','location','block','spec','below']+cols)
assert not z.duplicated(['unit','location','spec']).any()
print('hourly profiles',len(cube))
print(z.groupby('spec')[cols+['below']].mean())
z.to_csv(out/'exposure.csv.gz',index=False)
