"""Diagnose actual vertical brackets without treating missing as clear."""
import numpy as np
from kiri.vertical import adjacent_interpolate

DIRECT=("rh","cover","lwc")
def bracket(h,values,target,ground=np.nan,max_gap=250.):
    h=np.asarray(h,float);v=np.asarray(values,float)
    if h.ndim!=1 or len(h)<2 or v.shape!=(3,len(h)):raise ValueError("profile shape")
    if not np.isfinite(h).all() or not np.all(np.diff(h)>0) or not np.isfinite(target):
        return "invalid_profile",np.nan,np.full(3,np.nan)
    if target<h[0]:
        reason="below_model_ground" if np.isfinite(ground) and target<ground else "below_lowest_center"
        return reason,np.nan,np.full(3,np.nan)
    if target>h[-1]:return "above_highest_center",np.nan,np.full(3,np.nan)
    j=int(np.searchsorted(h,target,side="left"))
    gap=0. if h[j]==target else float(h[j]-h[j-1])
    if gap>max_gap:return "excessive_gap",gap,np.full(3,np.nan)
    q=np.array([adjacent_interpolate(h,x,np.array([target]),max_gap_m=max_gap)[0] for x in v])
    return ("direct_bracket" if np.isfinite(q).all() else "missing_field"),gap,q
