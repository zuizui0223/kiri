"""Conditional geometry; independent of optical visibility and fog classification."""
import numpy as np
from scipy.special import ndtri
from .core import contact_probability

def contact_states(z,base,top,sigma,edge_m=50):
    """Disjoint vertical categories conditional on horizontally present liquid layer.
    Shared Gaussian height displacement. edge_m is a sensitivity parameter, not
    a validated physical threshold. Does not account for horizontal cloud edges.
    """
    z,b,t,s=np.broadcast_arrays(*[np.asarray(a,float) for a in (z,base,top,sigma)])
    if not np.isfinite(edge_m) or edge_m<0:raise ValueError("invalid edge distance")
    valid=np.isfinite(z+b+t+s)&(t>=b)&(s>0)
    p=contact_probability(z,b,t,s)
    deep=np.where(t-b>=2*edge_m,contact_probability(z,b+edge_m,t-edge_m,s),0.)
    near=contact_probability(z,b-edge_m,t+edge_m,s)-p
    return {k:np.where(valid,np.clip(v,0,1),np.nan) for k,v in
            {"contact":p,"interior":deep,"edge_contact":p-deep,
             "near_noncontact":near,"far_noncontact":1-p-near}.items()}

def partial_contact_stats(elevation,base,top,sigma,draws=1024):
    """Shared layer uncertainty in a footprint, not independent draws by pixel.
    Conditional on horizontal cloud coverage across the entire footprint.
    """
    z=np.sort(np.asarray(elevation,float).ravel())
    z=z[np.isfinite(z)]
    if not len(z) or not np.isfinite(base+top+sigma) or top<base or sigma<=0 or draws<32:
        return {k:np.nan for k in ("mean_area_fraction","p_any","p_partial","p_all","q05","q95")}
    e=sigma*ndtri((np.arange(draws)+.5)/draws)
    n=np.searchsorted(z,top+e,side="right")-np.searchsorted(z,base+e,side="left")
    q=n/len(z)
    return dict(mean_area_fraction=float(q.mean()),p_any=float((n>0).mean()),
                p_partial=float(((n>0)&(n<len(z))).mean()),p_all=float((n==len(z)).mean()),
                q05=float(np.quantile(q,.05)),q95=float(np.quantile(q,.95)))
