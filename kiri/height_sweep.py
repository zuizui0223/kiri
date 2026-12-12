"""Range-add temporal summaries on exact sorted occupied heights.
Support/threshold decisions match tile_query.query + LiquidSummary.
LWC mean uses double-precision affine accumulation (not per-slot float32 rounding).
No height bin rounding, no extrapolation or inferred atmospheric resolution.
"""
import numpy as np

def _range_add(arr,a,b,v):
    if a<b:
        arr[a]+=v;arr[b]-=v

def _transition(x,a,b,h0,h1,v0,v1,threshold,increasing):
    """First true for increasing values, first false for decreasing.
    Match the actual float32 interpolation comparison used by tile_query.
    """
    lo,hi=a,b
    while lo<hi:
        m=(lo+hi)//2
        y=float(np.float32(v0+(v1-v0)*((x[m]-h0)/(h1-h0))))
        yes=y>=threshold
        if yes==increasing:hi=m
        else:lo=m+1
    return lo

def summarize_sweep(h,l,ground,heights,thresholds=(.001,.01,.05),max_gap=250.):
    h,l,ground,x=map(lambda v:np.asarray(v,float),(h,l,ground,heights))
    th=np.asarray(thresholds,float)
    if (h.ndim!=2 or h.shape!=l.shape or h.shape[0]<1 or h.shape[1]<2
        or ground.shape!=(h.shape[0],) or x.ndim!=1 or len(x)<1
        or not np.isfinite(x).all() or np.any(np.diff(x)<=0) or not np.isfinite(max_gap) or max_gap<=0):
        raise ValueError("invalid profile or sorted unique heights")
    if th.ndim!=1 or len(th)<1 or np.any(~np.isfinite(th)|(th<0)) or np.any(np.diff(th)<=0):
        raise ValueError("invalid thresholds")
    if np.any(np.isinf(l)|(np.isfinite(l)&(l<0))):raise ValueError("invalid liquid")
    n=len(x);center=float(x[n//2])
    count=np.zeros(n+1,np.int64);intercept=np.zeros(n+1,float);slope=np.zeros(n+1,float)
    hits=np.zeros((len(th),n+1),np.int64)
    for z,v,g in zip(h,l,ground):
        z=z[::-1];v=v[::-1]
        if not np.isfinite(g) or not np.isfinite(z).all() or g>=z[0] or np.any(np.diff(z)<=0):
            continue
        # Explicit level centers have support even if adjacent levels do not.
        idx=np.searchsorted(x,z)
        for j,k in enumerate(idx):
            if k<n and x[k]==z[j] and np.isfinite(v[j]):
                value=float(np.float32(v[j]))
                _range_add(count,k,k+1,1);_range_add(intercept,k,k+1,value)
                for r,t in enumerate(th):
                    if value>=t:_range_add(hits[r],k,k+1,1)
        # Strictly interior points only; each level center counted once.
        left=np.searchsorted(x,z[:-1],side="right")
        right=np.searchsorted(x,z[1:],side="left")
        for j,(a,b) in enumerate(zip(left,right)):
            dz=z[j+1]-z[j]
            v0,v1=v[j],v[j+1]
            if a>=b or dz>max_gap or not np.isfinite(v0+v1):continue
            m=(v1-v0)/dz
            _range_add(count,a,b,1);_range_add(slope,a,b,m)
            _range_add(intercept,a,b,v0+m*(center-z[j]))
            for r,t in enumerate(th):
                if v0==v1:
                    if float(np.float32(v0))>=t:_range_add(hits[r],a,b,1)
                else:
                    inc=v1>v0
                    cut=_transition(x,a,b,z[j],z[j+1],v0,v1,t,inc)
                    if inc:_range_add(hits[r],cut,b,1)
                    else:_range_add(hits[r],a,cut,1)
    valid=np.cumsum(count[:-1]);hit=np.cumsum(hits[:,:-1],axis=1)
    if np.any((valid<0)|(valid>len(h))) or np.any((hit<0)|(hit>valid[None,:])):
        raise RuntimeError("range accounting failure")
    total=np.cumsum(intercept[:-1])+np.cumsum(slope[:-1])*(x-center)
    # tiny negative cancellation is possible; never return negative amount.
    if np.any((valid>0)&(total<-1e-7)):raise RuntimeError("negative affine accumulation")
    total=np.maximum(total,0)
    frac=lambda a,b:np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b>0)
    return dict(valid_slots=valid,scheduled_slots=len(h),coverage=valid/len(h),
                mean_lwc=frac(total,valid),exceedance_fraction_valid=frac(hit,valid),
                exceedance_lower=hit/len(h),exceedance_upper=(hit+len(h)-valid)/len(h))
