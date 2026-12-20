"""Fixed, contiguous external calendar; no observed fog values enter selection."""
import numpy as np
import pandas as pd
from kiri.fog_run_probability import observed_windows

YEAR=2019
def calendar():
    rows=[]
    for month in range(1,13):
        for day in (3,17):
            start=pd.Timestamp(year=YEAR,month=month,day=day,tz="UTC")
            for h in range(48):
                rows.append(dict(slot=start+pd.Timedelta(hours=h),window=f"{month:02d}:{day:02d}",hour_in_window=h))
    d=pd.DataFrame(rows)
    if d.slot.duplicated().any() or len(d)!=1152:raise RuntimeError("calendar identity")
    return d

def label_windows(y,t,h,k):
    """Strict nominal-hour windows with actual report spacing 30–90 min.
    Missing/ambiguous state anywhere is unresolved, not nonfog.
    """
    y,t,h=np.asarray(y,float),np.asarray(t,float),np.asarray(h,int)
    if y.ndim!=1 or not(y.shape==t.shape==h.shape):raise ValueError("label shape")
    if not np.isfinite(t[np.isfinite(y)]).all():raise ValueError("missing report time")
    link=np.r_[False,(h[1:]==h[:-1]+1)]
    dt=np.r_[np.nan,np.diff(t)]
    ok=link&(dt>=30)&(dt<=90)
    return observed_windows(y,link,ok,k)

def positive_run_count(y,h,t):
    """Positive runs within each sampled window, not continuous duration."""
    y,h,t=np.asarray(y,float),np.asarray(h,int),np.asarray(t,float)
    yes=y==1
    edge=np.r_[False,(h[1:]==h[:-1]+1)&(np.diff(t)>=30)&(np.diff(t)<=90)]
    return int((yes&~(np.r_[False,yes[:-1]]&edge)).sum())
