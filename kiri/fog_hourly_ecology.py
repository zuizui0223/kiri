"""Hourly synchronous, illumination-stratified fog labels on fixed pairs.

Same day/night solar thresholds as the physical diel diagnostic. Approximate
astronomical elevation, not measured irradiance or organism activity.
"""
import numpy as np
import pandas as pd
from kiri.satellite_metrics import solar_elevation
from kiri.fog_observation_support import COMMON
from kiri.fog_season_window import phase_pair

HOURS=pd.date_range("2021-01-01","2022-01-01",freq="h",inclusive="left",tz="UTC")
WINDOWS=("warm_all","warm_day","warm_night","cold_all","cold_day","cold_night")
MAX_OFFSET_DIFFERENCE=20.

def masks(year,high,low):
    t=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
    t=t[~((t.month==2)&(t.day==29))]
    if len(t)!=8760:raise ValueError("non-leap hourly calendar")
    a=np.asarray(solar_elevation(t,high.lon,high.lat),float)
    b=np.asarray(solar_elevation(t,low.lon,low.lat),float)
    if not np.isfinite(a+b).all():raise ValueError("solar geometry")
    warm=np.asarray(t.month.isin(range(4,10)),bool)
    day=(a>=10)&(b>=10);night=(a<=-5)&(b<=-5)
    return {prefix+"_"+reg:season&illum for prefix,season in (("warm",warm),("cold",~warm))
        for reg,illum in (("all",np.ones(8760,bool)),("day",day),("night",night))}

def contrast(h,l,ho,lo,mask):
    h,l,ho,lo=np.asarray(h,float),np.asarray(l,float),np.asarray(ho,float),np.asarray(lo,float)
    mask=np.asarray(mask,bool)
    if any(x.shape!=(8760,) for x in (h,l,ho,lo,mask)):
        raise ValueError("hourly lattice")
    for x in (h,l):
        if np.isinf(x).any() or not np.isin(x[np.isfinite(x)],[0.,1.]).all():
            raise ValueError("binary label domain")
    if (np.isfinite(h)&~np.isfinite(ho)).any() or (np.isfinite(l)&~np.isfinite(lo)).any():
        raise ValueError("known label missing actual timestamp")
    if any((np.abs(x[np.isfinite(x)])>20.+1e-9).any() for x in (ho,lo)):
        raise ValueError("offset support")
    known=mask&np.isfinite(h)&np.isfinite(l)
    ok=known&(np.abs(ho-lo)<=MAX_OFFSET_DIFFERENCE)
    planned=int(mask.sum())
    n=int(ok.sum())
    if planned==0:
        return dict(planned=0,common_known=0,synchronous=0,coverage=0.,min_month=0.,min_hour_group=0.,
                    supported=False,contrast=None,high_positive=0,low_positive=0)
    month=np.asarray(HOURS.month);hour=np.asarray(HOURS.hour)
    month_cov=[float(ok[x].mean()) for m in range(1,13) if (x:=mask&(month==m)).any()]
    hour_cov=[float(ok[x].mean()) for j in range(4) if (x:=mask&(hour//6==j)).any()]
    supported=bool(n/planned>=.8 and min(month_cov)>=.75 and min(hour_cov)>=.75)
    hp=int(h[ok].sum());lp=int(l[ok].sum())
    return dict(planned=planned,common_known=int(known.sum()),synchronous=n,coverage=float(n/planned),
        min_month=min(month_cov),min_hour_group=min(hour_cov),supported=supported,
        contrast=float((hp-lp)/n) if supported else None,
        high_positive=hp,low_positive=lp)

def phase_summary(arrays,high,low):
    if len(arrays)!=4:raise ValueError("four years required")
    rows={k:[] for k in WINDOWS}
    for year,(h,l,ho,lo) in zip(range(2021,2025),arrays):
        m=masks(year,high,low)
        for name in WINDOWS:rows[name].append(contrast(h,l,ho,lo,m[name]))
    out=[]
    for name,rr in rows.items():
        ok=all(r["supported"] for r in rr)
        early=float(np.mean([r["contrast"] for r in rr[:2]])) if ok else None
        late=float(np.mean([r["contrast"] for r in rr[2:]])) if ok else None
        out.append(dict(window=name,supported=ok,early=early,late=late,
            retained=bool(ok and early>1e-12 and late>1e-12),
            reversed_both=bool(ok and early<-1e-12 and late<-1e-12),
            any_reversal=bool(ok and (early<-1e-12 or late<-1e-12)),
            any_tie=bool(ok and (abs(early)<=1e-12 or abs(late)<=1e-12)),
            years_supported=sum(r["supported"] for r in rr),
            planned=sum(r["planned"] for r in rr),common_known=sum(r["common_known"] for r in rr),
            synchronous=sum(r["synchronous"] for r in rr),
            high_positive=sum(r["high_positive"] for r in rr),low_positive=sum(r["low_positive"] for r in rr),
            minimum_year_coverage=min(r["coverage"] for r in rr),
            min_month=min(r["min_month"] for r in rr),min_hour_group=min(r["min_hour_group"] for r in rr)))
    return out
