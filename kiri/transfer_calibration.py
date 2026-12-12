"""Probability transfer diagnostics without changing the underlying weather score.

Calibration parameters must be fitted only on the calibration partition.
All probabilities are bounded; no test-label-dependent correction is allowed.
"""
import hashlib
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq,minimize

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
    """Fixed penalty toward slope 1; monotone recalibration, intercept unpenalized."""
    z,y=np.asarray(z,float),np.asarray(y,float)
    if z.shape!=y.shape or not len(z) or not np.isfinite(z).all() or set(np.unique(y))!={0.,1.}:raise ValueError("invalid slope fit")
    def fun(v):
        a,b=v;u=a+b*z
        loss=np.sum(np.logaddexp(0,u)-y*u)+.5*(b-1.)**2
        e=expit(u)-y
        return float(loss),np.array([e.sum(),np.dot(e,z)+b-1.])
    fit=minimize(fun,[offset_fit(z,y),1.],jac=True,method="L-BFGS-B",
                 bounds=[(-80.,80.),(0.,5.)],options={"ftol":1e-13,"gtol":1e-7,"maxiter":1000})
    if not fit.success or not np.isfinite(fit.x).all():raise RuntimeError("calibration optimizer failed")
    return float(fit.x[0]),float(fit.x[1])
