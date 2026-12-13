"""Observation-conditioned probabilities. Unknown is never zero.
The caller must supply independently classified observation support and
probabilities calibrated in the corresponding regimes; this module does not
infer upper-cloud opacity or fog from a spectral threshold.
"""
import numpy as np
from .core import exposure
REGIMES=("satellite_supported","upper_cloud_obscured","unknown","no_data")

def route_probabilities(regime,p_fused,p_weather):
    """Use separate calibrated experts. Unavailable expert => NaN, no fallback.
    p_weather must be calibrated on independently observed obscured cases.
    The upper cloud spectrum may define regime but not directly detect lower fog.
    """
    r,f,w=np.broadcast_arrays(np.asarray(regime),np.asarray(p_fused,float),
                              np.asarray(p_weather,float))
    if not np.isin(r,REGIMES).all():raise ValueError("invalid observation regime")
    for p in (f,w):
        if np.any(np.isinf(p)|(np.isfinite(p)&((p<0)|(p>1)))):
            raise ValueError("invalid probability")
    p=np.where(r=="satellite_supported",f,np.where(r=="upper_cloud_obscured",w,np.nan))
    source=np.where(np.isfinite(p),np.where(r=="satellite_supported","fused","weather_only"),"unresolved")
    return p,source

def exposure_by_support(probability,hours,source,axis=0):
    """Separate expected fog-hours by evidence; missing intervals remain bounded.
    Bounds assume calibrated predictions in covered slots; they are not confidence intervals.
    """
    p,h,s=np.broadcast_arrays(np.asarray(probability,float),np.asarray(hours,float),np.asarray(source))
    if not np.isin(s,["fused","weather_only","unresolved"]).all():raise ValueError("invalid source")
    if np.any(np.isfinite(p)!=(s!="unresolved")):raise ValueError("inconsistent support and probability")
    result=exposure(p,h,axis=axis)
    for label in ("fused","weather_only","unresolved"):
        result[label+"_hours"]=np.where(s==label,h,0).sum(axis=axis)
        if label!="unresolved":
            result[label+"_expected_fog_hours"]=np.where(s==label,p*h,0).sum(axis=axis)
    return result
