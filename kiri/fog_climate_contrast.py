"""Weather-only contrasts on geographically matched station pairs.
Frozen climate matching; earlier two-year orientation, later two-year validation.
Descriptive scope: station visibility-label rates, not plot exposure or causal effect.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R=6371.
BASE=["temperature","precipitation","elevation","lat","lon"]
EXTRA=["precip_seasonality","precip_driest_quarter"]
YEARS=["2021","2022","2023","2024"]
THRESHOLD=.005

def distance(lat,lon,y,x):
    a,b,c,d=np.deg2rad([lat,lon,y,x])
    h=np.sin((a-c)/2)**2+np.cos(a)*np.cos(c)*np.sin((b-d)/2)**2
    return float(2*R*np.arcsin(np.sqrt(np.clip(h,0,1))))

def pairs(s,seasonal=False):
    """Disjoint station pairs within each study rectangle, selected only on
    coordinates and climatological covariates. No fog value enters cost."""
    if s.station.duplicated().any():raise ValueError("duplicate station")
    cols=BASE+(EXTRA if seasonal else [])
    s=s[np.isfinite(s[cols]).all(axis=1)].copy()
    s=s.sort_values("station")
    out=[]
    for region,g in s.groupby("study_region",sort=True):
        a=list(g.itertuples(index=False));options=[]
        for i,x in enumerate(a):
            for j in range(i+1,len(a)):
                y=a[j]
                km=distance(x.lat,x.lon,y.lat,y.lon)
                t=abs(x.temperature-y.temperature)
                p=abs(np.log((x.precipitation+1)/(y.precipitation+1)))
                z=abs(x.elevation-y.elevation)
                if not 20<=km<=200 or t>2 or p>np.log(1.25) or z>100:continue
                score=t/2+p/np.log(1.25)+z/100+km/200
                if seasonal:
                    ss=abs(x.precip_seasonality-y.precip_seasonality)
                    dr=abs(np.log((x.precip_driest_quarter+5)/(y.precip_driest_quarter+5)))
                    if ss>15 or dr>np.log(1.5):continue
                    score+=ss/15+dr/np.log(1.5)
                options.append((score,x.station,y.station,km,t,p,z))
        used=set()
        for score,x,y,km,t,p,z in sorted(options):
            if x in used or y in used:continue
            used.update([x,y])
            out.append(dict(study_region=region,a=x,b=y,distance_km=km,
                            temp_gap_C=t,precip_logratio=p,elevation_gap_m=z))
    return pd.DataFrame(out,columns=["study_region","a","b","distance_km","temp_gap_C","precip_logratio","elevation_gap_m"])

def evaluate(s,p):
    """Orientation fixed from 2021–22; hold out 2023–24.
    All pairs reported; contrast threshold .005 is a predeclared separate sensitivity.
    """
    if p.empty:return p.assign(early_difference=pd.Series(dtype=float),late_difference=pd.Series(dtype=float))
    if pd.concat([p.a,p.b]).duplicated().any():raise ValueError("station reuse")
    q=s.set_index("station")
    a=q.loc[p.a,YEARS].to_numpy(float);b=q.loc[p.b,YEARS].to_numpy(float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):raise ValueError("missing complete-year rates")
    x=(a[:,:2]-b[:,:2]).mean(axis=1)
    y=(a[:,2:]-b[:,2:]).mean(axis=1)
    d=p.copy();d["early_difference"]=x;d["late_difference"]=y
    d["late_oriented_difference"]=np.sign(x)*y
    d["early_nonzero"]=abs(x)>1e-12
    d["early_strong"]=abs(x)>=THRESHOLD
    d["same_direction"]=(np.sign(x)==np.sign(y))&d.early_nonzero&(abs(y)>1e-12)
    return d

def summary(d):
    n=len(d)
    if not n:return dict(pairs=0,early_nonzero=0,early_strong=0,same_direction=0,
                          rho=None,median_absolute_early_pp=None,median_late_oriented_pp=None)
    x=d.early_difference.to_numpy();y=d.late_difference.to_numpy()
    def section(v):
        if not len(v):return dict(n=0,same_direction=0,fraction=None,median_late_oriented_pp=None)
        return dict(n=len(v),same_direction=int(v.same_direction.sum()),
                    fraction=float(v.same_direction.mean()),
                    median_late_oriented_pp=float(100*v.late_oriented_difference.median()))
    return dict(pairs=n,early_nonzero=int(d.early_nonzero.sum()),early_strong=int(d.early_strong.sum()),
                same_direction=int(d.same_direction.sum()),
                rho=float(spearmanr(x,y).statistic) if n>=10 and np.std(x)>0 and np.std(y)>0 else None,
                median_absolute_early_pp=float(100*np.median(abs(x))),
                median_late_oriented_pp=float(100*d.late_oriented_difference.median()),
                median_distance_km=float(d.distance_km.median()),
                median_temperature_gap_C=float(d.temp_gap_C.median()),
                median_precip_ratio=float(np.exp(d.precip_logratio.median())),
                median_elevation_gap_m=float(d.elevation_gap_m.median()),
                all_nonzero=section(d[d.early_nonzero]),strong_early=section(d[d.early_strong]))
