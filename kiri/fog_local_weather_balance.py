"""Matched observed surface-weather sensitivity; not causal adjustment."""
import numpy as np
from kiri.synchronous_fog_contrasts import HOURS,DAYS,matched_bins,standardized

FIELDS=("t_K","depression_K","wind_ms")
CALIPERS={"primary":(2.,1.,1.),"strict":(1.,.5,.5)}

def weather_masks(a,b,lag):
    if lag not in (0,1):raise ValueError("lag")
    for q in (a,b):
        if any(np.asarray(q[k]).shape!=(HOURS,) for k in ("fog","time",*FIELDS)):
            raise ValueError("hour lattice")
    ta,tb=a["time"],b["time"]
    same=np.isfinite(ta)&np.isfinite(tb)&(abs(ta-tb)<=20)
    weather=np.column_stack([a[k] for k in FIELDS]+[b[k] for k in FIELDS])
    valid=np.isfinite(weather).all(axis=1)
    diff=abs(weather[:,:3]-weather[:,3:])
    if lag:
        # Prior-hour weather must come from the actual preceding report at
        # each station, not a nearest available report across a long gap.
        good=np.r_[False, same[:-1]&valid[:-1]&(np.diff(ta)>=40)&(np.diff(ta)<=80)&(np.diff(tb)>=40)&(np.diff(tb)<=80)]
        diff=np.vstack([np.full((1,3),np.nan),diff[:-1]])
        valid=good
    complete=same&valid
    return complete,{name:complete&(diff<=np.asarray(spec)+1e-12).all(axis=1) for name,spec in CALIPERS.items()}

def evaluate(a,b,minimum):
    mask=np.ones(DAYS,bool)
    ya,yb=a["fog"],b["fog"]
    def score(m):
        x,n=matched_bins(np.where(m,ya,np.nan),a["time"],np.where(m,yb,np.nan),b["time"])
        return standardized(x,n,mask,minimum)
    r={"original":score(np.ones(HOURS,bool))}
    for lag in (0,1):
        complete,masks=weather_masks(a,b,lag)
        r[f"lag{lag}_complete"]=score(complete)
        for name,m in masks.items():r[f"lag{lag}_{name}"]=score(m)
    for lag in (0,1):
        n=r[f"lag{lag}_complete"]["known_slots"]
        if not r[f"lag{lag}_strict"]["known_slots"]<=r[f"lag{lag}_primary"]["known_slots"]<=n<=r["original"]["known_slots"]:
            raise ValueError("nested weather support")
    return r
