"""Exploratory structural constraints, NOT a calibrated fine-resolution fog field."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler

def fraction_bounds(n,k,v):
    """Given scheduled samples n, classified v, liquid k, unknown may be liquid.
    Bounds refer only to the recorded samples, not climate uncertainty."""
    n,k,v=np.broadcast_arrays(np.asarray(n,float),np.asarray(k,float),np.asarray(v,float))
    if np.any(~np.isfinite(n+k+v)|(n<=0)|(k<0)|(v<k)|(n<v)):raise ValueError("invalid counts")
    return k/n,(k+n-v)/n

def loss(p,y):
    p=np.clip(p,1e-9,1-1e-9)
    return -np.mean(y*np.log(p)+(1-y)*np.log1p(-p))

def gated_fit(x,c,y):
    """p = model total cloud fraction * sigmoid(linear predictor).
    Physical candidate at common support, NOT an identity for point lidar samples.
    No assertion that a mass ratio is a phase probability."""
    x,c,y=np.asarray(x,float),np.asarray(c,float),np.asarray(y,float)
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(c+y)|(c<0)|(c>1)|(y<0)|(y>1)):raise ValueError("invalid inputs")
    scale=StandardScaler().fit(x);z=scale.transform(x)
    def objective(b):
        p=c*expit(b[0]+z@b[1:])
        return loss(p,y)+.01*np.sum(b[1:]**2)
    r=minimize(objective,np.zeros(x.shape[1]+1),method="L-BFGS-B",bounds=[(-15,15)]*(x.shape[1]+1))
    if not r.success:raise RuntimeError(str(r.message))
    return scale,r.x
def gated_eta(model,x):
    scale,b=model
    return b[0]+scale.transform(np.asarray(x,float))@b[1:]
def gated_calibrate(eta,c,y):
    def objective(b):return loss(c*expit(b[0]+b[1]*eta),y)+.005*(b[1]-1)**2
    r=minimize(objective,[0.,1.],method="L-BFGS-B",bounds=[(-15,15),(0,10)])
    if not r.success:raise RuntimeError(str(r.message))
    return r.x
def gated_predict(model,cal,x,c):
    return np.asarray(c)*expit(cal[0]+cal[1]*gated_eta(model,x))
def brier_bounds(p,lo,hi):
    p,lo,hi=np.broadcast_arrays(np.asarray(p,float),np.asarray(lo,float),np.asarray(hi,float))
    if np.any(~np.isfinite(p+lo+hi)|(p<0)|(p>1)|(lo<0)|(hi>1)|(lo>hi)):raise ValueError("invalid bounds")
    a=p*p+lo*(1-2*p);b=p*p+hi*(1-2*p)
    return float(np.minimum(a,b).mean()),float(np.maximum(a,b).mean())
