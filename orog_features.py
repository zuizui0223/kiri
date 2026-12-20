import pandas as pd,numpy as np
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
d=pd.read_csv('dem/sites.csv',dtype={'key':str})
ix=d.ok.to_numpy()
d=d[ix].reset_index(drop=True)
dem=np.load('dem/terrain.npz')
z=d.z.to_numpy()
ring=dem['ring'][ix]
assert np.isfinite(ring).all()
topo=np.clip((z[:,None]-ring[:,:,:5].mean(2)+z[:,None]-ring.mean(2)-np.maximum(ring.max(2)-z[:,None],0))/600,-1,1)
ts=[];arr=[]
for j in range(20):
 with np.load(f'met/oro{j}.npz') as f:
    assert np.allclose(f['sites'][ix],d[['y','x','z']])
    ts.extend(f['t'])
    arr.append(f['data'][:,:,ix])
    wt=np.prod(1-np.abs(f['sites'][ix,None,:2]-f['corners'][ix])*4,axis=2)
assert np.allclose(wt.sum(1),1)
t=pd.DatetimeIndex(ts).sort_values()
assert t.nunique()==len(t)==2190
h,c,u,v,temp,q,msl=np.concatenate(arr)[np.argsort(ts)].transpose(1,0,2,3,4)
del arr
assert np.isfinite([r.mean() for r in [h,c,u,v,temp,q,msl]]).all()
def mix(x):return (x*wt).sum(2)
def at(a,alt=z):
 k=(h>alt[None,:,None,None]).sum(-1)
 assert (k>0).all()
 k=np.minimum(k,h.shape[-1]-1)
 def g(r,i):return np.take_along_axis(r,i[...,None],axis=-1)[...,0]
 w=np.clip((alt[:,None]-g(h,k))/(g(h,k-1)-g(h,k)),0,1)
 return g(a,k-1)*w+g(a,k)*(1-w)
T=at(temp)
Q=at(q)
p=msl[...,0]*np.exp(-9.80665*z[:,None]/(287.05*(T+.00325*z[:,None])))
rh=mix(Q*p/(.622+.378*Q)/(611.2*np.exp(17.67*(T-273.15)/(T-29.65))))
a=(rh>=.95).reshape(-1,3,len(z))
duration=np.cumprod(a[:,::-1],axis=1).sum(1)
assert (t[2::3]-t[::3]==pd.Timedelta(hours=2)).all()
lo=50*np.floor(z/50)
mci=mix(at(c,lo)+(at(c,lo+50)-at(c,lo))*((z-lo)/50)[:,None])
u,v=mix(at(u)),mix(at(v))
sector=np.rint(np.arctan2(-u,-v)*8/np.pi).astype(int)%16
exposure=topo[np.arange(len(d)),sector]
speed=np.hypot(u,v)
# Each cloud layer is the union of contiguous occupied model-level cells.
mid=(h[...,1:]+h[...,:-1])/2
upper=np.concatenate([h[...,:1],mid],axis=-1)
lower=np.concatenate([mid,h[...,-1:]],axis=-1)
gap=np.maximum(np.maximum(lower-z[:,None,None],z[:,None,None]-upper),0)
cloud=c>=.1
near=np.where(cloud,gap,np.inf).min(-1)
contact=mix(np.exp(-near/150))
base=np.where(cloud,lower,np.inf).min(-1)
cb=mix(np.where(np.isfinite(base),base,0))/np.maximum(mix(np.isfinite(base)),1e-10)
cb[mix(np.isfinite(base))==0]=np.nan
below=mix(h[...,-1]>=z[:,None])
d.to_csv(out/'meta.csv',index=False)
dat=pd.DataFrame(dict(key=np.tile(d.key.values,len(t)//3),time=t[2::3].repeat(len(d)),duration=duration.ravel()))
for name,r in dict(mci=mci,exposure=exposure,speed=speed,sector=sector,contact=contact,base=cb,rh=rh,below=below).items():
 dat[name]=r[2::3].ravel()
dat.to_csv(out/'weather.csv.gz',index=False)
print(dat.describe().to_string())
