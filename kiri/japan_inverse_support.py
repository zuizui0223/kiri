"""Fixed cell geometry and vertical queries for Japan's archived V0.10 support."""
import numpy as np
import pandas as pd

W,E,S,N=125,146,24,46
RES=12
CONTROLS=["temperature","precipitation","elevation","total_cloud"]

def geometry():
    ix,iy=np.meshgrid(np.arange(W*RES,E*RES),np.arange(S*RES,N*RES))
    ix,iy=ix.ravel(),iy.ravel()
    # Whole 2-degree regions; 0.25-degree buffers on both sides of edges.
    x,y=ix%(2*RES),iy%(2*RES)
    good=(x>=3)&(x<21)&(y>=3)&(y<21)
    ix,iy=ix[good],iy[good]
    rx,ry=ix//24,iy//24
    return pd.DataFrame(dict(cell_id=[f"{a}:{b}" for a,b in zip(ix,iy)],
        ix=ix,iy=iy,lon=(ix+.5)/RES,lat=(iy+.5)/RES,
        region=[f"{a}:{b}" for a,b in zip(rx,ry)],
        block=[f"{a}:{b}" for a,b in zip(ix//12,iy//12)],
        split=np.where((rx+ry)%2==0,"discovery","validation")))

def query_columns(h,v,target,max_gap=250.):
    """Descending heights (level,cell); adjacent finite bracket only."""
    h=np.asarray(h,float);v=np.asarray(v,float);z=np.asarray(target,float)
    if h.ndim!=2 or v.shape!=h.shape or z.shape!=(h.shape[1],):
        raise ValueError("vertical dimensions")
    h=h[::-1];v=v[::-1]
    ok=np.isfinite(h).all(axis=0)&(np.diff(h,axis=0)>0).all(axis=0)&np.isfinite(z)
    j=(h<z[None,:]).sum(axis=0)
    k=np.clip(j,1,len(h)-1);idx=np.arange(len(z))
    lo,hi=h[k-1,idx],h[k,idx]
    a,b=v[k-1,idx],v[k,idx]
    with np.errstate(divide="ignore",invalid="ignore"):
        result=a+(b-a)*(z-lo)/(hi-lo)
    good=ok&(j>0)&(j<len(h))&np.isfinite(a)&np.isfinite(b)&((hi-lo)<=max_gap)
    j0=np.clip(j,0,len(h)-1)
    exact=ok&(j<len(h))&(z==h[j0,idx])&np.isfinite(v[j0,idx])
    return np.where(exact,v[j0,idx],np.where(good,result,np.nan))
