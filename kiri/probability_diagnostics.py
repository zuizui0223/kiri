"""Calibration diagnostics for frozen station probabilities; never refit predictions."""
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import brentq,minimize

def calibration_diagnostics(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.ndim!=1 or y.shape!=p.shape or not len(y) or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("invalid probability inputs")
    z=logit(np.clip(p,1e-9,1-1e-9))
    r=dict(mean_prediction=float(p.mean()),observed_fraction=float(y.mean()),
           observed_minus_predicted=float(y.mean()-p.mean()),intercept_slope_fixed_one=None,
           intercept_joint=None,slope=None)
    if len(np.unique(y))<2:return r
    r["intercept_slope_fixed_one"]=float(brentq(lambda a:float((expit(a+z)-y).mean()),-60.,60.))
    if np.std(z)<1e-10:return r
    # Diagnose intercept and slope; no use of fitted values for subsequent prediction.
    mu=z.mean();sd=z.std();w=(z-mu)/sd
    def fn(b):
        u=b[0]+b[1]*w
        return float(np.mean(np.logaddexp(0,u)-y*u))
    def jac(b):
        e=expit(b[0]+b[1]*w)-y
        return np.array([e.mean(),np.mean(e*w)])
    fit=minimize(fn,[mu,sd],jac=jac,method="L-BFGS-B",bounds=[(-60.,60.),(-60.,60.)],
                 options={"ftol":1e-13,"gtol":1e-9,"maxiter":1000})
    if not fit.success or np.any(abs(fit.x)>59.9) or np.max(abs(jac(fit.x)))>1e-5:return r
    a,b=fit.x
    r.update(intercept_joint=float(a-b*mu/sd),slope=float(b/sd))
    return r

def reliability(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    if y.shape!=p.shape or y.ndim!=1 or not np.isin(y,[0,1]).all() or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("invalid reliability inputs")
    cuts=[0,.0025,.005,.01,.02,.05,.10,.20,.50,1.]
    rows=[]
    for i,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
        m=(p>=lo)&((p<=hi) if i==len(cuts)-2 else (p<hi))
        if m.any():
            rows.append(dict(lo=lo,hi=hi,n=int(m.sum()),fog=int(y[m].sum()),mean_prediction=float(p[m].mean()),observed=float(y[m].mean())))
    return rows
