"""Vectorized interpolation on a sorted physical height profile.
No extrapolation, no interpolation across missing data or excessive gaps."""
import numpy as np
def query(z,v,h,max_gap=250.):
    z=np.asarray(z,float);v=np.asarray(v,float);h=np.asarray(h,float)
    if z.ndim!=1 or v.shape!=z.shape or len(z)<2 or max_gap<=0:raise ValueError("invalid profile")
    if not np.isfinite(z).all() or np.any(np.diff(z)<=0):return np.full(h.shape,np.nan,dtype="float32")
    i=np.searchsorted(z,h,side="left")
    j=np.clip(i,1,len(z)-1)
    lo,hi=z[j-1],z[j];vl,vh=v[j-1],v[j]
    with np.errstate(invalid="ignore",divide="ignore"):
        w=(h-lo)/(hi-lo);inter=vl+(vh-vl)*w
    ok=(i>0)&(i<len(z))&np.isfinite(h)&np.isfinite(vl)&np.isfinite(vh)&(hi-lo<=max_gap)
    out=np.where(ok,inter,np.nan)
    k=np.minimum(i,len(z)-1)
    exact=(i<len(z))&np.isfinite(h)&(h==z[k])&np.isfinite(v[k])
    return np.where(exact,v[k],out).astype("float32")
