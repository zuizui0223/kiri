"""Transfer diagnostics for sampled report-state uncertainty, not true fog CIs."""
import math
import numpy as np
import pandas as pd
from scipy.stats import beta

LEVEL=.90
MIN_SITES=30
MIN_BLOCKS=15

def validate_count(k,n):
    k,n=np.broadcast_arrays(np.asarray(k,float),np.asarray(n,float))
    if not np.isfinite(k).all() or not np.isfinite(n).all() or np.any((n<=0)|(k<0)|(k>n)) or not np.equal(k,np.floor(k)).all() or not np.equal(n,np.floor(n)).all():
        raise ValueError("invalid event counts")
    return k,n

def center(k,n):
    k,n=validate_count(k,n)
    return np.arcsin(np.sqrt((k+.5)/(n+1.)))

def error_score(k,n,ref):
    k,n=validate_count(k,n);y=np.asarray(ref,float)
    if y.shape!=k.shape or not np.isfinite(y).all() or np.any((y<0)|(y>1)):raise ValueError("invalid reference")
    return np.sqrt(n)*np.abs(center(k,n)-np.arcsin(np.sqrt(y)))

def calibrate(k,n,ref,block,level=LEVEL):
    """Conservative block-maximum source error quantile, no exchangeability claim."""
    k,n=validate_count(k,n)
    if not 0<level<1 or len(k)!=len(block):raise ValueError("invalid calibration")
    s=error_score(k,n,ref)
    maxima=pd.DataFrame(dict(block=block,score=s)).groupby("block",sort=True).score.max().to_numpy()
    m=len(maxima);r=math.ceil((m+1)*level)
    ans=dict(sites=len(k),blocks=m,level=level,order_statistic=r,gate=False,q=None)
    if len(k)<MIN_SITES or m<MIN_BLOCKS or r>m:return ans
    ans.update(gate=True,q=float(np.sort(maxima)[r-1]))
    return ans

def calibrated_interval(k,n,q):
    k,n=validate_count(k,n)
    if not np.isfinite(q) or q<0:raise ValueError("invalid quantile")
    z=center(k,n);w=q/np.sqrt(n)
    return np.sin(np.maximum(0,z-w))**2,np.sin(np.minimum(np.pi/2,z+w))**2

def binomial_interval(k,n,level=LEVEL):
    """Exact binomial benchmark; hourly report states need not be iid."""
    k,n=validate_count(k,n)
    if not 0<level<1:raise ValueError("invalid level")
    alpha=1-level
    lo=np.where(k==0,0.,beta.ppf(alpha/2,k,n-k+1))
    hi=np.where(k==n,1.,beta.ppf(1-alpha/2,k+1,n-k))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():raise ValueError("interval failure")
    return lo,hi

def interval_stats(y,lo,hi,block):
    y,lo,hi=map(lambda a:np.asarray(a,float),(y,lo,hi))
    if not(y.shape==lo.shape==hi.shape) or any(not np.isfinite(a).all() for a in (y,lo,hi)) or np.any((lo<0)|(hi>1)|(lo>hi)|(y<0)|(y>1)):raise ValueError("interval domain")
    if not len(y):return {"sites":0}
    covered=(y>=lo-1e-12)&(y<=hi+1e-12)
    width=hi-lo
    r=dict(sites=len(y),coverage=float(covered.mean()),mean_width=float(width.mean()),median_width=float(np.median(width)),
       below=int((y<lo-1e-12).sum()),above=int((y>hi+1e-12).sum()))
    a=pd.DataFrame(dict(block=block,c=covered.astype(float))).groupby("block").c.agg(["sum","size"]).to_numpy(float)
    if len(a)>=5:
        rng=np.random.default_rng(66)
        z=a[rng.integers(0,len(a),size=(1000,len(a)))].sum(axis=1)
        r["coverage_block95"]=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist()
    return r
