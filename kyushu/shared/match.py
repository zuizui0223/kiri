"""Rain-restricted paired contrasts, July 2020. Unmatched hours stay unchanged."""
import numpy as np,pandas as pd
from scipy.interpolate import RegularGridInterpolator
s=pd.read_csv('shared/local.csv.gz')
a=np.load('july.npz')
v,c=[a[k].reshape(31,24,-1) for k in ['vpd','cf']]
f=[np.load(f'tp_{i}.npz') for i in range(4)]
p=np.maximum(0,np.concatenate([u['metres'] for u in f])*1000)
r=RegularGridInterpolator((f[0]['lat'],f[0]['lon']),p.transpose(1,2,0))(s[['y','x']].values).T
assert np.allclose(r.sum(0),s.rain_mm)
dry=r<.1
past=np.vstack([np.zeros(len(s)),(~dry).cumsum(0)])
out=s[['x','y']].copy()
for h in [1,6]:
    mask=np.zeros_like(dry)
    mask[h-1:]=past[h:]==past[:-h]
    mask=mask.reshape(c.shape)
    ref=(c<=.05)&mask
    n=ref.sum(0)
    hit=(c>=.25)&mask&(n>=3)
    diff=(v*ref).sum(0)/np.maximum(1,n)-v
    out['d'+str(h)]=(diff*hit).mean((0,1))
    out['h'+str(h)]=hit.sum((0,1))
    out['eligible'+str(h)]=((c>=.25)&mask).sum((0,1))
out.to_csv('shared/matched.csv.gz',index=False)
