"""Externally specified adult-flight calendar audit, not an ecological fit."""
import numpy as np
import pandas as pd
from kiri.fog_hourly_ecology import HOURS,contrast
from kiri.satellite_metrics import solar_elevation

FLIGHT={"Orthosia_cerasi":(3,4),"Tyria_jacobaeae":(5,6,7)}
REGIMES=("all","day","night")
WINDOWS=tuple(f"{sp}_{period}_{reg}" for sp in FLIGHT for period in ("flight","other") for reg in REGIMES)

def masks(year,high,low):
    t=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
    t=t[~((t.month==2)&(t.day==29))]
    if len(t)!=len(HOURS):raise ValueError("hourly lattice")
    a=np.asarray(solar_elevation(t,high.lon,high.lat),float)
    b=np.asarray(solar_elevation(t,low.lon,low.lat),float)
    if not np.isfinite(a+b).all():raise ValueError("solar geometry")
    illumination={"all":np.ones(len(t),bool),"day":(a>=10)&(b>=10),"night":(a<=-5)&(b<=-5)}
    out={}
    for sp,months in FLIGHT.items():
        m=np.asarray(t.month.isin(months),bool)
        for period,window in (("flight",m),("other",~m)):
            for reg,z in illumination.items():out[f"{sp}_{period}_{reg}"]=window&z
    return out

def summarize(arrays,high,low):
    if len(arrays)!=4:raise ValueError("four years")
    rows={k:[] for k in WINDOWS}
    for year,(h,l,ho,lo) in zip(range(2021,2025),arrays):
        ms=masks(year,high,low)
        for k in WINDOWS:rows[k].append(contrast(h,l,ho,lo,ms[k]))
    out=[]
    for name,r in rows.items():
        ok=all(x["supported"] for x in r)
        early=float(np.mean([x["contrast"] for x in r[:2]])) if ok else None
        late=float(np.mean([x["contrast"] for x in r[2:]])) if ok else None
        out.append(dict(window=name,supported=ok,early=early,late=late,
            retained=bool(ok and early>1e-12 and late>1e-12),
            reversed_both=bool(ok and early<-1e-12 and late<-1e-12),
            any_reversal=bool(ok and (early<-1e-12 or late<-1e-12)),
            any_tie=bool(ok and (abs(early)<=1e-12 or abs(late)<=1e-12)),
            years_supported=sum(x["supported"] for x in r),
            planned=sum(x["planned"] for x in r),synchronous=sum(x["synchronous"] for x in r),
            high_positive=sum(x["high_positive"] for x in r),low_positive=sum(x["low_positive"] for x in r),
            min_coverage=min(x["coverage"] for x in r)))
    return out

def representative_support(sites,w,history):
    """Point-to-station inventory, not trap coordinates or eligibility."""
    from kiri.fog_climate_contrast import distance
    if len(sites)!=12 or sites.site.duplicated().any() or len(w)!=237 or w.station.duplicated().any():
        raise ValueError("metadata roster")
    valid=history[(history.year==2015)&history.status.eq("supported")]
    if valid.station.duplicated().any():raise ValueError("2015 keys")
    out=[]
    for s in sites.itertuples(index=False):
        z=sorted((distance(s.lat,s.lon,r.lat,r.lon),str(r.station)) for r in w.itertuples(index=False))
        out.append(dict(site=s.site,name=s.name,distance_km=z[0][0],next_km=z[1][0],station=z[0][1],
            weather_2015=z[0][1] in set(valid.station)))
    return pd.DataFrame(out)
