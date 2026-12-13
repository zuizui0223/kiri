"""Station-level expected flows on a known contiguous hourly lattice.

Occupancy = initiation + continuation on each linked edge. These are
expected report-state transitions, not continuous physical fog episodes.
"""
import numpy as np
from scipy.stats import spearmanr

def expected_flows(previous,current,q01,q11):
    a,b,c,d=[np.asarray(x,float) for x in (previous,current,q01,q11)]
    if not(a.shape==b.shape==c.shape==d.shape) or any(not np.isfinite(x).all() or np.any((x<0)|(x>1)) for x in (a,b,c,d)):
        raise ValueError("invalid probability arrays")
    onset=(1-a)*c;retained=a*d
    if not np.allclose(onset+retained,b,atol=1e-10,rtol=0):
        raise ValueError("state recurrence identity")
    return onset,retained

def ratio(x,y):
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    return np.divide(x,y,out=np.full(x.shape,np.nan),where=y>0)

def rho(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    m=np.isfinite(a)&np.isfinite(b)
    if m.sum()<3 or len(np.unique(a[m]))<2 or len(np.unique(b[m]))<2:return None
    return float(spearmanr(a[m],b[m]).statistic)

def rate_metrics(obs,pred):
    a,b=np.asarray(obs,float),np.asarray(pred,float)
    m=np.isfinite(a)&np.isfinite(b)
    a,b=a[m],b[m]
    if not len(a):return {"sites":0}
    return dict(sites=len(a),mean_observed=float(a.mean()),mean_predicted=float(b.mean()),
        bias=float((b-a).mean()),mae=float(np.abs(b-a).mean()),
        rmse=float(np.sqrt(np.mean((b-a)**2))),spearman=rho(a,b))

def site_bootstrap_gain(y,a,b):
    y,a,b=map(lambda x:np.asarray(x,float),(y,a,b))
    m=np.isfinite(y)&np.isfinite(a)&np.isfinite(b)
    delta=(a[m]-y[m])**2-(b[m]-y[m])**2
    if len(delta)<5:return None
    rng=np.random.default_rng(59)
    v=delta[rng.integers(0,len(delta),size=(1000,len(delta)))].mean(axis=1)
    return dict(sites=len(delta),gain=float(delta.mean()),ci95=np.quantile(v,[.025,.975]).tolist())
