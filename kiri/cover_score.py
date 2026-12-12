"""Frozen cover-only candidate: supported-gate liquid fraction score.
Not all-weather occupancy, surface fog or a globally validated probability.
Portable scalar representation of the two fitted logistic pipelines.
"""
import numpy as np
from scipy.special import expit,logit

def predict_cover(c,params):
    c=np.asarray(c,float);ok=np.isfinite(c)&(c>=0)&(c<=1)
    a=params["first"];b=params["calibration"]
    x=logit(np.clip(np.where(ok,c,0),1e-6,1-1e-6))
    p=expit(a["intercept"]+a["coef"]*(x-a["mean"])/a["scale"])
    eta=logit(np.clip(p,1e-6,1-1e-6))
    q=expit(b["intercept"]+b["coef"]*(eta-b["mean"])/b["scale"])
    return np.where(ok,q,np.nan)

def scalar_pipeline(pipeline):
    sc=pipeline.named_steps["standardscaler"];m=pipeline.named_steps["logisticregression"]
    if sc.mean_.shape!=(1,) or sc.scale_.shape!=(1,) or m.coef_.shape!=(1,1) or list(m.classes_)!=[0,1]:
        raise ValueError("unexpected fitted model shape/classes")
    x=dict(mean=float(sc.mean_[0]),scale=float(sc.scale_[0]),coef=float(m.coef_[0,0]),intercept=float(m.intercept_[0]))
    if not all(np.isfinite(v) for v in x.values()) or x["scale"]<=0:raise ValueError("invalid scalar parameters")
    return x
