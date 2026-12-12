"""Height queries of coarse model profiles; not probabilities or observations."""
import numpy as np
def adjacent_interpolate(z,values,target,max_gap_m=1000):
    """Only bracket with consecutive supplied, valid levels. No extrapolation,
    no interpolation across missing values, ambiguous/inverted heights rejected."""
    z=np.asarray(z,float);v=np.asarray(values,float);h=np.asarray(target,float)
    if z.ndim!=1 or v.shape!=z.shape or max_gap_m<=0:raise ValueError("invalid profile")
    known=np.isfinite(z)
    if np.any(np.diff(z[known])<=0):raise ValueError("nonmonotone profile heights")
    out=np.full(h.shape,np.nan)
    for i in range(len(z)):
        if np.isfinite(z[i]) and np.isfinite(v[i]):
            out=np.where(h==z[i],v[i],out)
    for i in range(len(z)-1):
        if not np.all(np.isfinite([z[i],z[i+1],v[i],v[i+1]])):continue
        dz=z[i+1]-z[i]
        if not 0<dz<=max_gap_m:continue
        m=(h>z[i])&(h<z[i+1])
        out[m]=v[i]+(v[i+1]-v[i])*(h[m]-z[i])/dz
    return out
