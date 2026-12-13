"""Direct contrast calibration for observed report-state gradients.

Block-pair maxima retain site clustering when estimating a source
quantile. Block pairs share endpoints: this is NOT a conformal guarantee.
"""
import math
import numpy as np
import pandas as pd
from kiri.calendar_sampling_uncertainty import center,validate_count,MIN_SITES,MIN_BLOCKS
from kiri.calendar_rank_resolution import TOL

LEVELS=(.90,.95)

def geometry(k,n,i,j):
    k,n=validate_count(k,n)
    z=center(k,n)
    return z[i]-z[j],np.sqrt(1/n[i]+1/n[j])

def calibrate_pairs(k,n,y,blocks):
    k,n=validate_count(k,n);y=np.asarray(y,float);blocks=np.asarray(blocks,str)
    if not(k.ndim==1 and k.shape==y.shape==blocks.shape) or not np.isfinite(y).all() or np.any((y<0)|(y>1)):
        raise ValueError("invalid source")
    unique,b=np.unique(blocks,return_inverse=True)
    r=dict(sites=len(k),blocks=len(unique),gate=False,quantiles={},block_pairs=0)
    if len(k)<MIN_SITES or len(unique)<MIN_BLOCKS:return r
    i,j=np.triu_indices(len(k),1);m=b[i]!=b[j];i,j=i[m],j[m]
    x,s=geometry(k,n,i,j)
    t=np.arcsin(np.sqrt(y));err=np.abs(x-(t[i]-t[j]))/s
    a=np.minimum(b[i],b[j]);c=np.maximum(b[i],b[j])
    maxima=pd.DataFrame(dict(a=a,b=c,error=err)).groupby(["a","b"],sort=True).error.max().reset_index()
    if len(maxima)!=len(unique)*(len(unique)-1)//2:raise ValueError("missing source block pairs")
    def quantiles(v):
        v=np.sort(np.asarray(v,float))
        return {str(l):float(v[min(len(v),math.ceil((len(v)+1)*l))-1]) for l in LEVELS}
    r.update(gate=True,block_pairs=len(maxima),source_cross_block_site_pairs=len(i),quantiles=quantiles(maxima.error))
    # Sensitivity: remove every source block with all incident pairs.
    # Never use the target or select a favorable exclusion.
    drop=[quantiles(maxima.loc[maxima.a.ne(g)&maxima.b.ne(g),"error"]) for g in range(len(unique))]
    r["leave_source_block_out_quantiles"]={str(l):[min(z[str(l)] for z in drop),max(z[str(l)] for z in drop)] for l in LEVELS}
    return r

def contrast(k,n,i,j,q):
    if not np.isfinite(q) or q<0:raise ValueError("invalid source quantile")
    x,s=geometry(k,n,i,j)
    lo=np.maximum(-np.pi/2,x-q*s);hi=np.minimum(np.pi/2,x+q*s)
    # Do not invent a direction from unequal denominators and pseudocounts.
    p=np.asarray(k,float)/np.asarray(n,float);gap=p[i]-p[j]
    order=np.where((lo>TOL)&(gap>TOL),1,np.where((hi< -TOL)&(gap< -TOL),-1,0))
    return lo,hi,order

def coverage(y,i,j,lo,hi):
    a=np.arcsin(np.sqrt(np.asarray(y,float)))
    t=a[i]-a[j]
    if not len(t):return dict(pairs=0)
    return dict(pairs=len(t),coverage=float(np.mean((t>=lo-TOL)&(t<=hi+TOL))),
        mean_angular_width=float(np.mean(hi-lo)),below=int((t<lo-TOL).sum()),above=int((t>hi+TOL).sum()))
