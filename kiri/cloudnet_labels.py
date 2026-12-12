"""Conservative reference from Cloudnet classification and detection status.
Cloudnet is a synergistic retrieval (partly model-assisted), not exact phase truth.
https://cloudnet.fmi.fi/product/classification
"""
import numpy as np

def liquid_reference(target,detection,strict=False):
    """1: classified small liquid droplets, lidar-supported.
    0: clear/ice/aerosol/insect classification with selected detection support.
    NaN: unknown, clutter, attenuation ambiguity, precipitation-only, etc.
    Clear-sky status 0 (no echo) is weaker than status 9 (molecular scattering);
    strict sensitivity excludes the former. Neither means certain droplet absence.
    """
    c,d=np.broadcast_arrays(np.asarray(target,float),np.asarray(detection,float))
    out=np.full(c.shape,np.nan)
    pos=np.isin(c,[1,3,5,7])&np.isin(d,[1,3])
    neg=((c==0)&np.isin(d,[9] if strict else [0,9])) | ((c==4)&(d==3)) | (np.isin(c,[8,10])&np.isin(d,[1,3]))
    out[neg]=0.;out[pos]=1.
    return out

def nearest_gates(height,target,max_distance=40.):
    h=np.asarray(height,float);z=np.asarray(target,float)
    if h.ndim!=1 or not len(h) or not np.isfinite(h).all() or np.any(np.diff(h)<=0):raise ValueError("height must increase")
    i=np.searchsorted(h,z);a=np.clip(i-1,0,len(h)-1);b=np.clip(i,0,len(h)-1)
    j=np.where(abs(h[a]-z)<=abs(h[b]-z),a,b)
    return j,np.isfinite(z)&(z>=h[0])&(z<=h[-1])&(abs(h[j]-z)<=max_distance)
