"""Disjoint-calendar validation of modeled diel report-state exposure.

Reference excludes every planned model-input slot including warm-up.
Rates are conditional on available reports, not true annual occupancy.
"""
import numpy as np
from kiri.synchronous_fog_contrasts import HOURS,MONTH,MONTH_DAYS

MODELS=("baseline","smoothed","raw","onset_only","static_prior")
REGIMES=("day","night")
METRICS=("day","night","mean","contrast")
MONTH_HOUR=np.repeat(MONTH,24)
DAY=np.arange(HOURS)//24
WEIGHT=MONTH_DAYS/365.

def profile(values,sun,calendar,coverage,min_days,min_hours):
    y=np.asarray(values,float);sun=np.asarray(sun,float);m=np.asarray(calendar,bool)
    if y.shape!=(HOURS,) or sun.shape!=y.shape or m.shape!=y.shape or not np.isfinite(sun).all() or np.any((y[np.isfinite(y)]<0)|(y[np.isfinite(y)]>1)):
        raise ValueError("invalid profile")
    if not 0<coverage<=1:raise ValueError("coverage")
    out={}
    for name,reg in (("day",sun>=10),("night",sun<=-5)):
        records=[]
        for month in range(12):
            plan=m&reg&(MONTH_HOUR==month)
            ok=plan&np.isfinite(y)
            records.append((int(plan.sum()),int(ok.sum()),len(np.unique(DAY[ok])),float(y[ok].sum())))
        a=np.asarray(records,float);n,k,d,f=a.T
        cov=np.divide(k,n,out=np.zeros_like(n),where=n>0)
        good=(n>0)&(cov>=coverage)&(d>=min_days)&(k>=min_hours)
        gate=bool(good.all())
        out.update({name+"_gate":gate,name:float(np.dot(WEIGHT,f/k)) if gate else None,
                    name+"_lower":float(np.dot(WEIGHT,f/n)) if gate else None,
                    name+"_upper":float(np.dot(WEIGHT,(f+n-k)/n)) if gate else None,
                    name+"_known":int(k.sum()),name+"_planned":int(n.sum()),
                    name+"_months":int(good.sum()),name+"_min_coverage":float(cov.min()),
                    name+"_min_days":int(d.min())})
    out["gate"]=out["day_gate"] and out["night_gate"]
    for k in ("mean","contrast","contrast_lower","contrast_upper"):out[k]=None
    if out["gate"]:
        out.update(mean=(out["day"]+out["night"])/2,contrast=out["night"]-out["day"],
                   contrast_lower=out["night_lower"]-out["day_upper"],
                   contrast_upper=out["night_upper"]-out["day_lower"])
    return out

def site_profiles(y,lab,pred,sun,planned,target,coverage):
    y=np.asarray(y,float);lab=np.asarray(lab,float);planned=np.asarray(planned,bool);target=np.asarray(target,bool)
    if not np.isin(y[np.isfinite(y)],[0,1]).all() or not np.isin(lab[np.isfinite(lab)],[0,1]).all():
        raise ValueError("binary report labels")
    if np.any(target&~planned) or np.isfinite(lab[~target]).any():raise ValueError("calendar leakage")
    k=np.isfinite(lab)
    if not np.array_equal(y[k],lab[k]):raise ValueError("sparse label replay")
    ref=~planned
    out={"reference":profile(y,sun,ref,coverage,10,10),
         "observed_sparse":profile(lab,sun,target,.30,2,6)}
    for name in MODELS:
        a=np.asarray(pred[name],float)
        if not np.array_equal(np.isfinite(a),target):raise ValueError("incomplete or extraneous score calendar")
        out[name]=profile(a,sun,target,1.,2,6)
        out[name+"_matched"]=profile(np.where(k,a,np.nan),sun,target,.30,2,6)
    # Matched-score and observed-sparse eligibility must be identical.
    if any(out[name+"_matched"]["gate"]!=out["observed_sparse"]["gate"] for name in MODELS):
        raise ValueError("matched eligibility")
    return out
