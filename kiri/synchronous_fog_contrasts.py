"""Synchronous report contrasts with equal annual month/time-bin weights.

Target is a standardized *conditional matched-report* contrast, not
continuous fog or an all-hour annual rate. No labels at unreported slots.
"""
import math
import numpy as np
import pandas as pd

DAYS=365
HOURS=8760
MONTH_DAYS=np.array([31,28,31,30,31,30,31,31,30,31,30,31])
MONTH=np.repeat(np.arange(12),MONTH_DAYS)
WEIGHTS=np.repeat(MONTH_DAYS/365./4.,4)
MIN_DAYS=5
MAX_LAG_MIN=20.
LEVELS=(.90,.95)

def day_masks(phase=0):
    # Four-day discovery and reference blocks, one unused guard day
    # between them. Fixed relative to Jan 1 in either non-leap year.
    x=(np.arange(DAYS)+phase)%10
    return x<4,(x>=5)&(x<9)

def matched_bins(ya,ta,yb,tb,lag=MAX_LAG_MIN):
    ya,ta,yb,tb=map(lambda x:np.asarray(x,float),(ya,ta,yb,tb))
    if any(x.shape!=(HOURS,) for x in (ya,ta,yb,tb)):raise ValueError("hour lattice")
    for y,t in ((ya,ta),(yb,tb)):
        k=np.isfinite(y)
        if not np.isin(y[k],[0,1]).all() or not np.isfinite(t[k]).all():raise ValueError("invalid reports")
    m=np.isfinite(ya)&np.isfinite(yb)&(abs(ta-tb)<=lag)
    n=m.reshape(DAYS,4,6).sum(axis=2)
    a=np.where(m,ya,0.).reshape(DAYS,4,6).sum(axis=2)
    b=np.where(m,yb,0.).reshape(DAYS,4,6).sum(axis=2)
    x=np.divide(a-b,n,out=np.full(n.shape,np.nan),where=n>0)
    return x,n

def standardized(x,n,mask,min_days=MIN_DAYS):
    x=np.asarray(x,float);n=np.asarray(n,int);mask=np.asarray(mask,bool)
    if x.shape!=(DAYS,4) or n.shape!=x.shape or mask.shape!=(DAYS,):raise ValueError("bin shape")
    counts=[];sums=[];squares=[]
    for m in range(12):
        q=x[mask&(MONTH==m)]
        counts.extend(np.isfinite(q).sum(axis=0))
        sums.extend(np.nansum(q,axis=0))
        squares.extend(np.nansum(q*q,axis=0))
    c=np.asarray(counts,float);a=np.asarray(sums,float);b=np.asarray(squares,float)
    result=dict(known_slots=int(n[mask].sum()),day_bins=int(c.sum()),min_days=int(c.min()),
        strata_ge_min=int((c>=min_days).sum()),gate=bool((c>=min_days).all()),
        delta=None,scale=None)
    if not result["gate"]:return result
    mean=a/c
    # One total pseudo squared residual distributed across strata avoids
    # zero scale for observed all-zero contrasts. Dependence and finite
    # reference sampling are handled empirically, not by an iid z claim.
    ss=np.maximum(0,b-a*a/c)
    var=(ss+1./48.)/(c*(c-1.))
    result.update(delta=float(np.dot(WEIGHTS,mean)),scale=float(np.sqrt(np.dot(WEIGHTS**2,var))))
    return result

def measure(ya,ta,yb,tb,phase=0,min_days=MIN_DAYS,lag=MAX_LAG_MIN):
    x,n=matched_bins(ya,ta,yb,tb,lag)
    a,b=day_masks(phase)
    return standardized(x,n,a,min_days),standardized(x,n,b,min_days)

def calibrate(d):
    q=d[d.sample_gate&d.reference_gate].copy()
    q=q[q.block_a.ne(q.block_b)].copy()
    n=len(set(q.station_a)|set(q.station_b));blocks=set(q.block_a)|set(q.block_b)
    r=dict(pairs=len(q),sites=n,blocks=len(blocks),block_pairs=0,gate=False,quantiles={})
    if n<30 or len(blocks)<15 or len(q)<30:return r
    a=q.block_a.to_numpy(str);b=q.block_b.to_numpy(str)
    lo=np.where(a<b,a,b);hi=np.where(a<b,b,a)
    score=abs(q.sample_delta-q.reference_delta)/q.sample_scale
    if not np.isfinite(score).all():raise ValueError("invalid contrast error")
    z=pd.DataFrame(dict(a=lo,b=hi,score=score)).groupby(["a","b"]).score.max().to_numpy(float)
    r["block_pairs"]=len(z)
    if len(z)<30:return r
    # Pandas Copy-on-Write may expose a read-only NumPy view.
    z=np.sort(z)
    r.update(gate=True,quantiles={str(l):float(z[min(len(z),math.ceil((len(z)+1)*l))-1]) for l in LEVELS})
    return r

def decision(delta,scale,q):
    d,s=np.asarray(delta,float),np.asarray(scale,float)
    if not np.isfinite(q) or q<0:raise ValueError("invalid quantile")
    return np.where(np.isfinite(d)&np.isfinite(s)&(d-q*s>1e-12),1,
        np.where(np.isfinite(d)&np.isfinite(s)&(d+q*s< -1e-12),-1,0))
