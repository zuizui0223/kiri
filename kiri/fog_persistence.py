"""Observed hourly fog persistence with explicit missing-state censoring.

An observed run is a run of positive reports on adjacent nominal hours with
acceptable actual-time spacing. It is not evidence of continuous fog between
reports. All null expectations condition on the exact observed-label mask.
"""
import numpy as np

def validate(y,t,g):
    y=np.asarray(y,float);t=np.asarray(t,float);g=np.asarray(g,int)
    if y.ndim!=1 or y.shape!=t.shape or y.shape!=g.shape or (g<0).any():raise ValueError("array shape/group")
    known=np.isfinite(y)
    if np.isinf(y).any() or not np.isin(y[known],[0,1]).all() or not np.isfinite(t[known]).all():
        raise ValueError("invalid label or observation time")
    return y,t,g,known

def lag_stats(y,t,g,lag,mask=None):
    """Exact fixed-marginal null for two distinct slots.

    Permute labels within station/month/UTC-hour strata independently.
    When both endpoints belong to one stratum, use sampling without replacement.
    Endpoint masks are fixed before labels, e.g. solar illumination.
    """
    y,t,g,known=validate(y,t,g)
    if not isinstance(lag,int) or not 0<lag<len(y):raise ValueError("lag")
    n=np.bincount(g[known],minlength=int(g.max())+1)
    m=np.bincount(g[known],weights=y[known],minlength=len(n))
    # np.bincount returns integer dtype for an empty weighted input.
    p=np.divide(m,n,out=np.zeros(len(n),dtype=float),where=n>0)
    dt=t[lag:]-t[:-lag]
    keep=known[:-lag]&known[lag:]&(dt>=lag*60-30)&(dt<=lag*60+30)
    if mask is not None:
        mask=np.asarray(mask,bool)
        if mask.shape!=y.shape:raise ValueError("mask shape")
        keep &= mask[:-lag]&mask[lag:]
    i=np.flatnonzero(keep);j=i+lag
    a,b=g[i],g[j]
    expected=p[a]*p[b]
    same=a==b
    if same.any():
        k=a[same]
        if (n[k]<2).any():raise ValueError("same stratum needs two labels")
        expected[same]=m[k]*(m[k]-1)/(n[k]*(n[k]-1))
    x,z=y[i],y[j]
    return dict(pairs=len(i),previous_fog=int(x.sum()),next_fog=int(z.sum()),both_fog=int(np.dot(x,z)),
        clear_to_fog=int(((x==0)&(z==1)).sum()),fog_to_clear=int(((x==1)&(z==0)).sum()),
        expected_previous_fog=float(p[a].sum()),expected_next_fog=float(p[b].sum()),
        expected_both_fog=float(expected.sum()))

def positive_runs(y,t):
    y=np.asarray(y,float);t=np.asarray(t,float)
    y,t,_,known=validate(y,t,np.zeros(len(y),int))
    edge=known[:-1]&known[1:]&((t[1:]-t[:-1])>=30)&((t[1:]-t[:-1])<=90)
    ii=np.flatnonzero(y==1)
    if not len(ii):return []
    split=np.flatnonzero((np.diff(ii)!=1)|~edge[ii[:-1]])+1
    chunks=np.split(ii,split)
    rows=[]
    for a in chunks:
        start,end=int(a[0]),int(a[-1])
        left=bool(start>0 and edge[start-1] and y[start-1]==0)
        right=bool(end<len(y)-1 and edge[end] and y[end+1]==0)
        rows.append(dict(start=start,end=end,positive_reports=len(a),left_clear=left,right_clear=right,
            bounded_by_clear=left and right,positive_span_hours=float((t[end]-t[start])/60),
            observed_clear_bracket_hours=float((t[end+1]-t[start-1])/60) if left and right else None))
    if sum(r["positive_reports"] for r in rows)!=int((y==1).sum()):raise RuntimeError("run partition identity")
    return rows

def sampling_capture(start,end,step):
    """Fraction of fixed UTC-hour phases capturing >=1 or >=2 positive reports."""
    if not 0<=start<=end or not isinstance(step,int) or step<1:raise ValueError("sampling")
    n=np.bincount(np.arange(start,end+1)%step,minlength=step)
    return float((n>=1).mean()),float((n>=2).mean())
