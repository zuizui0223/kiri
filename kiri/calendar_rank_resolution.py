"""Resolution of spatial gradients with calendar-sampling uncertainty.

Non-overlap of marginal bands is a descriptive decision rule, not a
simultaneous confidence statement. No pair is treated as an independent
replicate. Missing/tied reference orders are distinguished from reversals.
"""
import numpy as np
import pandas as pd

TOL=1e-12

def pair_data(q):
    if q.STATION.duplicated().any() or q.block.isna().any():
        raise ValueError("invalid station identity")
    v=q[["k","n","reference_k","reference_n","y"]].to_numpy(float)
    if not np.isfinite(v).all() or np.any(v[:,1]<=0) or np.any(v[:,3]<=0):
        raise ValueError("invalid counts")
    p=v[:,0]/v[:,1];y=v[:,2]/v[:,3]
    if not np.allclose(y,v[:,4],rtol=0,atol=TOL) or np.any((p<0)|(p>1)|(y<0)|(y>1)):
        raise ValueError("rate identity")
    i,j=np.triu_indices(len(q),1)
    dy=y[i]-y[j];dp=p[i]-p[j]
    s=lambda z:np.where(z>TOL,1,np.where(z<-TOL,-1,0))
    return dict(i=i,j=j,p=p,y=y,ref=s(dy),point=s(dp),ref_gap=abs(dy),point_gap=abs(dp),
        same_zone=q.zone.to_numpy()[i]==q.zone.to_numpy()[j],
        same_elevation=q.elev_class.to_numpy()[i]==q.elev_class.to_numpy()[j],
        zero_sample=(v[i,0]==0)|(v[j,0]==0))

def interval_order(lo,hi,i,j):
    lo,hi=np.asarray(lo,float),np.asarray(hi,float)
    if not(lo.shape==hi.shape) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any((lo<0)|(hi>1)|(lo>hi)):
        raise ValueError("invalid marginal interval")
    return np.where(lo[i]>hi[j]+TOL,1,np.where(lo[j]>hi[i]+TOL,-1,0))

def rank_bounds(lo,hi):
    lo,hi=np.asarray(lo,float),np.asarray(hi,float)
    i,j=np.triu_indices(len(lo),1)
    order=interval_order(lo,hi,i,j)
    # Ascending ranks. Strict comparisons only: ties not invented.
    lower=np.ones(len(lo),int);upper=np.full(len(lo),len(lo),int)
    for a,b in [(i[order==1],j[order==1]),(j[order==-1],i[order==-1])]:
        np.add.at(lower,a,1);np.add.at(upper,b,-1)
    if (lower>upper).any():raise ValueError("rank range identity")
    return lower,upper

def decision_summary(order,ref,mask=None):
    order,ref=np.asarray(order,int),np.asarray(ref,int)
    m=np.ones(len(order),bool) if mask is None else np.asarray(mask,bool)
    a,b=order[m],ref[m]
    decided=a!=0;comparable=b!=0;both=decided&comparable
    agree=both&(a==b);reverse=both&(a!=b)
    n=len(a);n0=int(comparable.sum());n1=int(both.sum())
    def rate(x,y):return float(x/y) if y else None
    return dict(pairs=n,reference_distinct=n0,decisions=int(decided.sum()),joint_decisions=n1,
      correct=int(agree.sum()),reversed=int(reverse.sum()),decision_reference_ties=int((decided&~comparable).sum()),
      decision_fraction=rate(decided.sum(),n),reference_distinct_decision_fraction=rate(n1,n0),
      concordance=rate(agree.sum(),n1),reversal_fraction=rate(reverse.sum(),n1),
      correct_per_reference_distinct_pair=rate(agree.sum(),n0))

def paired_site_bootstrap(q,d,a,b,draws=1000):
    """Resample geographic blocks, preserving dependence of pairs via weights."""
    i,j=d["i"],d["j"];ref=d["ref"];valid=ref!=0
    _,idx=np.unique(q.block.to_numpy(str),return_inverse=True)
    n=int(idx.max()+1) if len(idx) else 0
    if n<5:return None
    decisions=[(x!=0)&valid for x in (a,b)]
    correct=[m&(x==ref) for x,m in zip((a,b),decisions)]
    rng=np.random.default_rng(67)
    values=[]
    for _ in range(draws):
        c=np.bincount(rng.integers(0,n,n),minlength=n)
        w=c[idx[i]]*c[idx[j]]
        den=float(w[valid].sum())
        if den<=0:continue
        ds=[float(w[m].sum()) for m in decisions]
        cs=[float(w[m].sum()) for m in correct]
        if min(ds)>0:
            values.append((ds[1]/den-ds[0]/den,cs[1]/ds[1]-cs[0]/ds[0],(cs[1]-cs[0])/den))
    if not values:return None
    z=np.asarray(values)
    return dict(blocks=n,valid_draws=len(z),decision_fraction_delta95=np.quantile(z[:,0],[.025,.975]).tolist(),
                concordance_delta95=np.quantile(z[:,1],[.025,.975]).tolist(),
                correct_yield_delta95=np.quantile(z[:,2],[.025,.975]).tolist())
