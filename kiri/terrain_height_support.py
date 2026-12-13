"""Vectorized physical support partition and separate neighboring-column diagnostics."""
import numpy as np
from kiri.point_score_raster import point_fields
from kiri.global_index import native_ids
from kiri.neighbor_height import stencil,distance_km

REASONS=("direct_lower18","direct_added36","below_model_ground","below_lowest_center",
         "above_highest_center","excessive_gap","missing_field","invalid_profile")

def classify(h,rh,cover,lwc,ground,target):
    """Same direct-field operator as V0.62, h ascending, exact occupied heights."""
    h,rh,cover,lwc,target=map(lambda x:np.asarray(x,float),(h,rh,cover,lwc,target))
    if h.shape!=(36,) or any(x.shape!=h.shape for x in (rh,cover,lwc)) or target.ndim!=1 or not np.isfinite(target).all():
        raise ValueError("profile/height shape")
    reason=np.full(len(target),7,np.uint8)
    v=point_fields(h,rh,cover,lwc,ground,target)
    if not np.isfinite(ground) or not np.isfinite(h).all() or ground>=h[0] or np.any(np.diff(h)<=0):
        if np.isfinite(v).any():raise ValueError("invalid profile was supported")
        return reason,v
    reason[:]=6
    reason[target<ground]=2
    reason[(target>=ground)&(target<h[0])]=3
    reason[target>h[-1]]=4
    j=np.searchsorted(h,target,side="left")
    k=np.clip(j,1,len(h)-1)
    exact=(j<len(h))&(h[np.minimum(j,len(h)-1)]==target)
    gap=(j>0)&(j<len(h))&~exact&(h[k]-h[k-1]>250.)
    reason[gap]=5
    direct=np.isfinite(v).all(axis=1)
    lower=point_fields(h[:18],rh[:18],cover[:18],lwc[:18],ground,target)
    old=np.isfinite(lower).all(axis=1)
    if np.any(old&~direct) or not np.allclose(lower[old],v[old],rtol=0,atol=0):
        raise ValueError("lower/extended overlap changed")
    reason[direct]=1;reason[old]=0
    if not np.array_equal(reason<2,direct):raise ValueError("reason partition")
    return reason,v

def archived_neighbors(lat,lon,j):
    """Return present 3x3 native neighbors and complete stencil denominator.

    Distances are native CENTER-to-CENTER, not pixel-to-center. Missing
    adjacent archived columns remain unqueried; no wrapping across archive
    gaps and no expansion to farther columns.
    """
    lat,lon=np.asarray(lat,float),np.asarray(lon,float)
    ids=native_ids(lon,lat)
    if len(np.unique(ids))!=len(ids):raise ValueError("duplicate native columns")
    index={int(c):i for i,c in enumerate(ids)}
    y,x=divmod(int(ids[j]),1440)
    wanted=[a*1440+b for a,b in stencil(y,x,721,1440) if (a,b)!=(y,x)]
    idx=np.array([index[c] for c in wanted if c in index],dtype=int)
    dist=distance_km(lat[j],lon[j],lat[idx],lon[idx])
    if np.any(dist<=0) or len(idx)>len(wanted):raise ValueError("neighbor geometry")
    return idx,dist,len(wanted)

def mix_neighbors(values,dist,n):
    """IDW across eligible archived point-height values only; unknown stays NaN."""
    dist=np.asarray(dist,float)
    if len(values)!=len(dist) or not np.isfinite(dist).all() or (dist<=0).any():
        raise ValueError("invalid distances")
    den=np.zeros(n);s=np.zeros((n,3));sd=np.zeros(n);cnt=np.zeros(n,np.uint8)
    lo=np.full(n,np.inf);hi=np.full(n,-np.inf)
    for v,d in zip(values,dist):
        v=np.asarray(v,float)
        if v.shape!=(n,3):raise ValueError("neighbor shape")
        good=np.isfinite(v).all(axis=1)
        w=1/max(float(d),1.)**2
        den+=good*w;cnt+=good
        s+=np.where(good[:,None],v,0.)*w;sd+=good*w*d
        lo=np.minimum(lo,np.where(good,v[:,2],np.inf))
        hi=np.maximum(hi,np.where(good,v[:,2],-np.inf))
    out=np.divide(s,den[:,None],out=np.full((n,3),np.nan),where=den[:,None]>0)
    dm=np.divide(sd,den,out=np.full(n,np.nan),where=den>0)
    spread=np.full(n,np.nan);ok=cnt>0;spread[ok]=hi[ok]-lo[ok]
    if not np.array_equal(np.isfinite(out).all(axis=1),ok):raise ValueError("neighbor support")
    return out,cnt,dm,spread
