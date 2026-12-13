"""Month-standardized diel report profiles on disjoint guarded calendars."""
import numpy as np
from kiri.synchronous_fog_contrasts import HOURS,DAYS,MONTH,MONTH_DAYS,day_masks
MIN_DAYS=5
REGIMES=("day","night")

def profile(y,sun,mask,coverage):
    y,sun=np.asarray(y,float),np.asarray(sun,float)
    mask=np.asarray(mask,bool)
    if y.shape!=(HOURS,) or sun.shape!=y.shape or mask.shape!=(DAYS,) or not np.isfinite(sun).all() or not np.isin(y[np.isfinite(y)],[0,1]).all():
        raise ValueError("profile lattice")
    if not 0<coverage<=1:raise ValueError("coverage")
    m=np.repeat(MONTH,24);take=np.repeat(mask,24)
    h=np.arange(HOURS)//24
    result={}
    for name,reg in (("day",sun>=10),("night",sun<=-5)):
        rows=[]
        for month in range(12):
            plan=take&reg&(m==month)
            known=plan&np.isfinite(y)
            n=int(plan.sum());k=int(known.sum());days=int(len(np.unique(h[known])))
            fg=int(np.sum(y[known]==1))
            rows.append((n,k,days,fg))
        a=np.array(rows,int);n,k,d,f=a.T
        frac=np.divide(k,n,out=np.zeros(12,float),where=n>0)
        ok=(n>0)&(d>=MIN_DAYS)&(frac>=coverage)
        gate=bool(ok.all())
        # Fixed month-length weights separately in each regime; no
        # outcome-dependent month weights and no imputation of missing.
        w=MONTH_DAYS/365.
        val=float(np.dot(w,f/k)) if gate else None
        lo=float(np.dot(w,f/n)) if gate else None
        hi=float(np.dot(w,(f+n-k)/n)) if gate else None
        result.update({name+"_gate":gate,name+"_rate":val,name+"_lower":lo,name+"_upper":hi,
            name+"_known":int(k.sum()),name+"_fog":int(f.sum()),name+"_planned":int(n.sum()),
            name+"_months":int(ok.sum()),name+"_min_coverage":float(frac.min()),name+"_min_days":int(d.min())})
    result["gate"]=result["day_gate"] and result["night_gate"]
    result["mean_rate"]=result["contrast"]=result["contrast_lower"]=result["contrast_upper"]=None
    if result["gate"]:
        d,n=result["day_rate"],result["night_rate"]
        result.update(mean_rate=(d+n)/2,contrast=n-d,
            contrast_lower=result["night_lower"]-result["day_upper"],
            contrast_upper=result["night_upper"]-result["day_lower"])
    return result

def evaluate(y,sun,phase,coverage):
    a,b=day_masks(phase)
    return profile(y,sun,a,coverage),profile(y,sun,b,coverage)
