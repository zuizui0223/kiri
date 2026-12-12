"""Probability transfer diagnostics without changing the underlying weather score.

Calibration parameters must be fitted only on the calibration partition.
All probabilities are bounded; no test-label-dependent correction is allowed.
"""
import hashlib
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq

def fold_id(value,kind,n=4):
    return int(hashlib.sha256(("kiri-v041:"+kind+":"+str(value)).encode()).hexdigest()[:16],16)%n

def logits(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError("invalid probability")
    return logit(np.clip(p,1e-9,1-1e-9))

def offset_fit(z,y,penalty=0.):
    z,y=np.asarray(z,float),np.asarray(y,float)
    if not len(z) or z.shape!=y.shape or not np.isfinite(z).all() or not np.isin(y,[0,1]).all():raise ValueError("invalid calibration rows")
    if penalty<0 or (penalty==0 and len(np.unique(y))<2):raise ValueError("unidentified intercept")
    return float(brentq(lambda a:float(np.sum(expit(z+a)-y)+penalty*a),-80.,80.))

def fit_slope(z,y):
    """Same penalized log loss and bounds as V0.41, solved by profiling.
    
    At each slope b, the strictly convex intercept problem is solved on
    [-80,80]. The profile derivative is monotone by convexity. A bracketed
    root or a bound gives the global optimum on b in [0,5].
    """
    z,y=np.asarray(z,float),np.asarray(y,float)
    if z.shape!=y.shape or z.ndim!=1 or not len(z) or not np.isfinite(z).all() or set(np.unique(y))!={0.,1.}:
        raise ValueError("invalid slope fit")
    def intercept(b):
        x=b*z
        def grad(a):return float(np.sum(expit(x+a)-y))
        if grad(-80.)>=0:return -80.
        if grad(80.)<=0:return 80.
        return float(brentq(grad,-80.,80.,xtol=1e-11))
    def derivative(b):
        a=intercept(b)
        return float(np.dot(expit(a+b*z)-y,z)+b-1.)
    lo,hi=derivative(0.),derivative(5.)
    if lo>=0.:b=0.
    elif hi<=0.:b=5.
    else:b=float(brentq(derivative,0.,5.,xtol=1e-11))
    a=intercept(b)
    ea=expit(a+b*z)-y
    ga=float(ea.sum());gb=float(np.dot(ea,z)+b-1.)
    # Verify box-constrained first-order optimality, including exact bounds.
    def residual(v,g,low,high):
        if v==low:return max(0.,-g)
        if v==high:return max(0.,g)
        return abs(g)
    if max(residual(a,ga,-80.,80.),residual(b,gb,0.,5.))>1e-5:
        raise RuntimeError("profile calibration failed KKT verification")
    return a,b
