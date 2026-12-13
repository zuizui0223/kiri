"""Source-only calibration of paired diel exposure.

Fit separate day/night report-state rates on an identical source site set.
Derive equal-regime mean and contrast from the two calibrated rates.
"""
import numpy as np
from kiri.exposure_climate_cv import fit_predict

TARGETS=("day","night","mean","contrast")

def coherent(day,night):
    d,n=np.broadcast_arrays(np.asarray(day,float),np.asarray(night,float))
    if not np.isfinite(d).all() or not np.isfinite(n).all() or np.any((d<0)|(d>1)|(n<0)|(n>1)):
        raise ValueError("invalid day/night rates")
    return dict(day=d,night=n,mean=(d+n)/2,contrast=n-d)

def calibrate(source,target,features):
    if len(source)<30 or not len(target):
        raise ValueError("insufficient calibration support")
    y=source[["observed_day","observed_night"]].to_numpy(float)
    if not np.isfinite(y).all() or np.any((y<0)|(y>1)):
        raise ValueError("source rate domain")
    if not features:
        return coherent(np.full(len(target),y[:,0].mean()),np.full(len(target),y[:,1].mean()))
    a=source[features].to_numpy(float);b=target[features].to_numpy(float)
    return coherent(fit_predict(a,y[:,0],b),fit_predict(a,y[:,1],b))

def features(q):
    q=q.copy()
    d=q.onset_only_day.to_numpy(float);n=q.onset_only_night.to_numpy(float)
    x=coherent(d,n)
    if not np.allclose(x["mean"],q.onset_only_mean,atol=1e-12,rtol=0) or not np.allclose(x["contrast"],q.onset_only_contrast,atol=1e-12,rtol=0):
        raise ValueError("incoherent exposure profile")
    q["model_log_mean"]=np.log1p(x["mean"]/.01)
    q["model_asinh_contrast"]=np.arcsinh(x["contrast"]/.01)
    return q

def error_partition(reference,observed_sparse,matched,full):
    r,o,m,p=map(lambda x:np.asarray(x,float),(reference,observed_sparse,matched,full))
    if not all(x.shape==r.shape and np.isfinite(x).all() for x in (o,m,p,r)):
        raise ValueError("common support")
    calendar=o-r;model=m-o;support=p-m
    total=p-r
    if not np.allclose(total,calendar+model+support,atol=1e-12,rtol=0):
        raise ValueError("error identity")
    return dict(total=total,calendar=calendar,model=model,support=support)
