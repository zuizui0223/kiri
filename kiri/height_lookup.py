"""Reusable native-column × absolute-height sample summaries.
Nearest-height approximation is explicit and audited; not new atmospheric resolution.
"""
import numpy as np
from kiri.tile_query import query
from kiri.temporal import LiquidSummary

def height_index(target,step):
    x=np.asarray(target,float)
    if not np.isfinite(step) or step<=0 or not np.isfinite(x).all():raise ValueError("finite target and positive step required")
    return np.floor(x/step+.5).astype("int64")

def summarize_profile(h,l,ground,heights,thresholds=(.001,.01,.05),max_gap=250.):
    """Same direct-support rules as V0.13, no lowest-level or below-ground proxy."""
    h,l,ground,heights=map(lambda x:np.asarray(x,float),(h,l,ground,heights))
    if h.ndim!=2 or h.shape!=l.shape or ground.shape!=(h.shape[0],) or heights.ndim!=1:
        raise ValueError("profile/height shape")
    s=LiquidSummary(heights.shape,thresholds)
    for z,v,g in zip(h,l,ground):
        if not np.isfinite(g) or not np.isfinite(z).all() or g>=z[-1]:
            a=np.full(heights.shape,np.nan)
        else:
            a=query(z[::-1],v[::-1],heights,max_gap=max_gap)
        s.update(a)
    return s.finish()

def select_heights(target,step):
    """Only occupied height bins; sorted IDs are deterministic across tiles."""
    ids=height_index(target,step)
    keys,inv=np.unique(ids,return_inverse=True)
    return keys.astype(float)*step,inv
