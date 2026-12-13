"""Joint probabilities on a discrete hourly lattice, not continuous fog duration."""
import numpy as np

def coupling_strength(n,previous_positive,current_positive,both_positive):
    """One fixed association parameter from training transition counts only."""
    if n<=0 or min(previous_positive,current_positive,both_positive)<0 or both_positive>min(previous_positive,current_positive) or previous_positive+current_positive-both_positive>n:
        raise ValueError("inconsistent transition counts")
    a,b,j=previous_positive/n,current_positive/n,both_positive/n
    den=min(a,b)-a*b
    if den<=0:raise ValueError("unidentified association")
    return float(np.clip((j-a*b)/den,0.,1.))

def conditional_coupling(previous,current,strength):
    """Convex mixture of independence and maximum positive dependence.

    Preserves both supplied marginal probabilities exactly. For previous=0,
    the conditional probability is immaterial; choose zero.
    """
    a,b=np.broadcast_arrays(np.asarray(previous,float),np.asarray(current,float))
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.any((a<0)|(a>1)|(b<0)|(b>1)) or not 0<=strength<=1:
        raise ValueError("invalid coupling")
    joint=(1-strength)*a*b+strength*np.minimum(a,b)
    return np.divide(joint,a,out=np.zeros_like(joint,dtype=float),where=a>0)

def smooth(p,linked,strength):
    p=np.asarray(p,float);link=np.asarray(linked,bool)
    if p.ndim!=1 or p.shape!=link.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not 0<=strength<=1:
        raise ValueError("invalid smoothing")
    if len(link) and link[0]:raise ValueError("first row must reset")
    q=p.copy()
    for i in range(1,len(q)):
        if link[i]:q[i]=(1-strength)*p[i]+strength*q[i-1]
    return q

def window_probability(p,q11,linked,k):
    """Probability of k consecutive positive states, starting at each row.

    q11[i] is the conditional probability at i given state=1 at i-1.
    Any window crossing a gap is unavailable, not assigned zero.
    """
    p,q=np.asarray(p,float),np.asarray(q11,float);link=np.asarray(linked,bool)
    if p.ndim!=1 or not (p.shape==q.shape==link.shape) or not isinstance(k,int) or k<1:
        raise ValueError("invalid window shape")
    if not np.isfinite(p).all() or not np.isfinite(q).all() or np.any((p<0)|(p>1)|(q<0)|(q>1)):
        raise ValueError("invalid probability")
    if len(link) and link[0]:raise ValueError("first row must reset")
    out=np.full(len(p),np.nan)
    n=len(p)-k+1
    if n<=0:return out
    v=p[:n].copy();ok=np.ones(n,bool)
    for j in range(1,k):
        v*=q[j:j+n];ok &= link[j:j+n]
    out[:n]=np.where(ok,v,np.nan)
    return out

def observed_windows(y,linked,valid_transition,k):
    y=np.asarray(y,float);link=np.asarray(linked,bool);valid=np.asarray(valid_transition,bool)
    if y.ndim!=1 or not (y.shape==link.shape==valid.shape) or not isinstance(k,int) or k<1:
        raise ValueError("invalid labels")
    if np.isinf(y).any() or not np.isin(y[np.isfinite(y)],[0.,1.]).all():raise ValueError("bad label")
    out=np.full(len(y),np.nan);n=len(y)-k+1
    if n<=0:return out
    known=np.isfinite(y[:n]);positive=y[:n]==1
    for j in range(1,k):
        known &= np.isfinite(y[j:j+n])&link[j:j+n]&valid[j:j+n]
        positive &= y[j:j+n]==1
    out[:n]=np.where(known,positive.astype(float),np.nan)
    return out
