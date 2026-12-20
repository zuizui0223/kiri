"""Outcome-blind thinning of a dense observed hourly label archive."""
import numpy as np
import pandas as pd
from kiri.fog_persistence import positive_runs

YEAR=2021
FIRST=pd.Timestamp("2021-01-01",tz="UTC")
HOURS=pd.date_range(FIRST,periods=8760,freq="h")

def schedules():
    """Fixed calendars and phase sensitivity; every design precedes outcomes."""
    h=HOURS
    out={}
    def add(family,phase,mask,expected):
        m=np.asarray(mask,bool)
        if m.shape!=(8760,) or m.sum()!=expected:raise ValueError("calendar count "+family)
        out[family+":"+phase]=(family,phase,m)
    for d in range(4):
        for u in range(6):
            phase=f"d{d}_u{u}"
            add("sparse192",phase,h.day.isin([1+d,8+d,15+d,22+d])&(h.hour%6==u),192)
    for u in range(6):
        add("sparse384",f"u{u}",h.day.isin([1,4,8,12,15,19,22,26])&(h.hour%6==u),384)
        add("all_year_6h",f"u{u}",h.hour%6==u,1460)
    for d in range(4):
        # 24 x 48h, first three hours reserved for model antecedents.
        mask=np.zeros(8760,bool);short=np.zeros(8760,bool)
        for month in range(1,13):
            for day in (3+d,17+d):
                i=int((pd.Timestamp(year=YEAR,month=month,day=day,tz="UTC")-FIRST).total_seconds()/3600)
                mask[i+3:i+48]=True
                if month in (1,4,7,10) and day==3+d:short[i:i+48]=True
        add("window1080",f"d{d}",mask,1080)
        add("cluster192",f"d{d}",short,192)
    # Same 1080-hour budget as contiguous calendar, spread over 90 days.
    # Fixed evenly spaced day indices; two alternating hourly phases.
    days=np.floor((np.arange(90)+.5)*365/90).astype(int)
    for phase in (0,1):
        add("spread1080",f"u{phase}",np.isin(np.arange(8760)//24,days)&(h.hour%2==phase),1080)
    from kiri.era5_transition_calendar import calendar
    add("window1440","original",h.isin(calendar().slot),1440)
    return out

def transitions(y,t,mask):
    y,t,m=np.asarray(y,float),np.asarray(t,float),np.asarray(mask,bool)
    k=np.isfinite(y)
    if y.ndim!=1 or not(y.shape==t.shape==m.shape) or not np.isin(y[k],[0,1]).all() or not np.isfinite(t[k]).all():raise ValueError("invalid hourly data")
    dt=np.diff(t)
    edge=m[:-1]&m[1:]&k[:-1]&k[1:]&(dt>=30)&(dt<=90)
    a,b=y[:-1][edge],y[1:][edge]
    return dict(edges=int(edge.sum()),previous_positive=int(a.sum()),onsets=int(((a==0)&(b==1)).sum()),joint=int(((a==1)&(b==1)).sum()))

def counts(y,m):
    y=np.asarray(y,float);m=np.asarray(m,bool)
    if y.shape!=m.shape:raise ValueError("mask shape")
    n=int(m.sum());k=int((m&np.isfinite(y)).sum());f=int((m&(y==1)).sum())
    return dict(planned=n,known=k,fg=f,coverage=k/n if n else np.nan,rate=f/k if k else np.nan,
      lower=f/n if n else np.nan,upper=(f+n-k)/n if n else np.nan)

def sample_one(y,t,m,bounded):
    a=counts(y,m);b=counts(y,~m)
    e=transitions(y,t,m);f=transitions(y,t,~m)
    r={**{"sample_"+k:v for k,v in a.items()},**{"complement_"+k:v for k,v in b.items()},
       **{"sample_"+k:v for k,v in e.items()},**{"complement_"+k:v for k,v in f.items()}}
    for label,z in [("sample",e),("complement",f)]:
        r[label+"_onset_rate"]=z["onsets"]/z["edges"] if z["edges"] else np.nan
        r[label+"_joint_rate"]=z["joint"]/z["edges"] if z["edges"] else np.nan
        r[label+"_persistence"]=z["joint"]/z["previous_positive"] if z["previous_positive"] else np.nan
    captured=[int(m[x["start"]:x["end"]+1].sum()) for x in bounded]
    r.update(bounded_runs=len(captured),runs_captured=int(sum(n>0 for n in captured)),runs_two_reports=int(sum(n>=2 for n in captured)))
    return r
