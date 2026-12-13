"""One-step Markov probability propagation, with explicit sequence resets.

Never pass observed fog labels to propagate. This uses predicted transition
probabilities, not sampled states or assumed continuous physical fog.
"""
import numpy as np

def propagate(p0,p1,baseline,linked):
    a,b,c=np.asarray(p0,float),np.asarray(p1,float),np.asarray(baseline,float)
    link=np.asarray(linked,bool)
    if a.ndim!=1 or not (a.shape==b.shape==c.shape==link.shape):
        raise ValueError("transition arrays must have the same 1D shape")
    for x in (a,b,c):
        if not np.isfinite(x).all() or np.any((x<0)|(x>1)):raise ValueError("invalid probability")
    if len(link) and link[0]:raise ValueError("first state must reset")
    p=np.empty(len(a),float);age=np.empty(len(a),int)
    for i in range(len(a)):
        if link[i]:
            p[i]=(1.-p[i-1])*a[i]+p[i-1]*b[i];age[i]=age[i-1]+1
        else:
            p[i]=c[i];age[i]=0
    return p,age
