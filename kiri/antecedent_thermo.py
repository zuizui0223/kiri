"""Observed paired antecedent thermodynamics, not a deployable fog retrieval."""
import numpy as np
QC={"0","1","4","5"}
def wind_speed(raw):
    a=str(raw).split(",")
    if len(a)!=5 or a[4] not in QC:return np.nan
    try:v=int(a[3])/10.
    except (ValueError,TypeError):return np.nan
    return v if 0<=v<=90 else np.nan

def oriented(a,b,fog_a):
    """Positive means the fog endpoint is higher for this variable."""
    a,b,y=np.broadcast_arrays(np.asarray(a,float),np.asarray(b,float),np.asarray(fog_a,float))
    if not np.isin(y,[0,1]).all():raise ValueError("binary discordant endpoint required")
    return (a-b)*np.where(y==1,1.,-1.)

def rank_lower(delta,tol=.1):
    d=np.asarray(delta,float)
    return np.where(np.isfinite(d),np.where(abs(d)<=tol,.5,(d<0).astype(float)),np.nan)
