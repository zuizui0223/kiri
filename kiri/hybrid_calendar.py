"""Equal-budget annual calendar designs with a shared disjoint reference."""
import numpy as np
from kiri.observed_calendar_sampling import HOURS,counts,transitions

BUDGET=1440
FAMILIES=("spread6","pairs3","triplets2","block6","block12","block24")
DAY_PHASES=(0,1,2)
CLOCK_PHASES=(0,4,8,12,16,20)

def schedules():
    """20 candidate days/month; all alternatives use exactly 1440 slots.

    The remaining calendar days are a common, untouched reference within
    each day phase. A rotating UTC phase avoids permanently sampling the
    same hours. Modulo-24 clock placement can split a burst at midnight;
    only actual adjacent selected nominal hours count as transitions.
    """
    month=np.asarray(HOURS.month);day=np.asarray(HOURS.day)
    hour=np.asarray(HOURS.hour)
    out={}
    for dp in DAY_PHASES:
        pool=np.zeros(len(HOURS),bool)
        chosen=[]
        for m in range(1,13):
            n=int(day[month==m].max())
            a=np.sort((np.floor((np.arange(20)+.5)*n/20).astype(int)+dp)%n+1)
            if len(np.unique(a))!=20:raise ValueError("duplicate candidate day")
            for j,d in enumerate(a):
                mask=(month==m)&(day==d)
                if mask.sum()!=24:raise ValueError("day count")
                pool|=mask
                chosen.append((m,j,mask))
        ref=~pool
        if pool.sum()!=5760 or ref.sum()!=3000:raise ValueError("common reference size")
        for cp in CLOCK_PHASES:
            for fam in FAMILIES:
                sample=np.zeros(len(HOURS),bool)
                for i,(m,j,mask) in enumerate(chosen):
                    start=(5*i+cp)%24
                    if fam=="spread6":offsets=(0,4,8,12,16,20)
                    elif fam=="pairs3":offsets=(0,1,8,9,16,17)
                    elif fam=="triplets2":offsets=(0,1,2,12,13,14)
                    elif fam=="block6":offsets=tuple(range(6))
                    elif fam=="block12":offsets=tuple(range(12)) if j%2==0 else ()
                    elif fam=="block24":offsets=tuple(range(24)) if j%4==0 else ()
                    else:raise ValueError(fam)
                    selected=(start+np.asarray(offsets,int))%24
                    sample|=mask&np.isin(hour,selected)
                if sample.sum()!=BUDGET or np.any(sample&ref):raise ValueError("budget/reference overlap")
                out[(dp,cp,fam)]=(sample,ref)
    return out

def measure(y,t,m):
    q=counts(y,m);e=transitions(y,t,m)
    return {**q,**e,"nominal_edges":int((m[:-1]&m[1:]).sum()),
      "onset_rate":e["onsets"]/e["edges"] if e["edges"] else np.nan,
      "joint_rate":e["joint"]/e["edges"] if e["edges"] else np.nan,
      "persistence":e["joint"]/e["previous_positive"] if e["previous_positive"] else np.nan}
