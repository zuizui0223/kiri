"""Vectorized interpolation of multiple native columns to common absolute heights."""
import numpy as np
def common_height_query(h,c,target,max_gap=250.):
    h,c,z=np.asarray(h,float),np.asarray(c,float),np.asarray(target,float)
    if h.ndim!=2 or h.shape!=c.shape or h.shape[0]<2 or z.ndim!=1 or not np.isfinite(z).all():
        raise ValueError("profile shape")
    # Inputs top to bottom. Match tile_query's direct interpolation convention.
    h=h[::-1];c=c[::-1]
    cols=np.arange(h.shape[1]);valid=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)>0).all(axis=0)
    out=np.full((len(z),h.shape[1]),np.nan,dtype="float32")
    for k,v in enumerate(z):
        i=(h<v).sum(axis=0);j=np.clip(i,1,len(h)-1)
        lo,hi=h[j-1,cols],h[j,cols];a,b=c[j-1,cols],c[j,cols]
        with np.errstate(invalid="ignore",divide="ignore"):
            x=a+(b-a)*(v-lo)/(hi-lo)
        ok=valid&(i>0)&(i<len(h))&np.isfinite(a)&np.isfinite(b)&(hi-lo<=max_gap)
        q=np.minimum(i,len(h)-1);exact=valid&(i<len(h))&(h[q,cols]==v)&np.isfinite(c[q,cols])
        out[k]=np.where(exact,c[q,cols],np.where(ok,x,np.nan)).astype("float32")
    return out
