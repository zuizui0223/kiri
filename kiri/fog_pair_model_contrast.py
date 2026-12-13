"""Compare predicted and observed pair contrasts on explicitly different calendars."""
import numpy as np
from kiri.fog_calendar_partition import weights,HOURS

def weighted_diff(a,b,mask,minimum):
    a,b=np.asarray(a,float),np.asarray(b,float)
    m=np.asarray(mask,bool)
    if any(x.shape!=(HOURS,) for x in (a,b,m)) or not np.isfinite(a[m]).all() or not np.isfinite(b[m]).all():
        raise ValueError("pair support")
    w,n=weights(m,minimum)
    return dict(gate=w is not None,hours=int(m.sum()),min_days=n,
                delta=float(np.dot(w[m],a[m]-b[m])) if w is not None else None)

def evaluate(a,b,pa,pb,planned,target):
    planned,target=np.asarray(planned,bool),np.asarray(target,bool)
    if planned.shape!=(HOURS,) or target.shape!=(HOURS,) or np.any(target&~planned) or set(pa)!=set(pb):
        raise ValueError("calendar")
    ya,yb=a["fog"],b["fog"]
    ta,tb=a["time"],b["time"]
    va,vb=a["visibility"],b["visibility"]
    sync=np.isfinite(ta)&np.isfinite(tb)&(abs(ta-tb)<=20)
    common=sync&np.isfinite(ya)&np.isfinite(yb)
    vis=sync&np.isfinite(va)&np.isfinite(vb)&~planned
    # Equal day-bin/month weights, exactly the V0.71 estimand.
    r={"annual":weighted_diff(ya,yb,common,10),
       "reference":weighted_diff(ya,yb,common&~planned,10),
       "sample":weighted_diff(ya,yb,common&target,2),
       "reference_lower":weighted_diff((ya==1).astype(float),(vb<1000).astype(float),vis,10),
       "reference_upper":weighted_diff((va<1000).astype(float),(yb==1).astype(float),vis,10)}
    for name in pa:
        x,y=pa[name],pb[name]
        if not np.array_equal(np.isfinite(x),target) or not np.array_equal(np.isfinite(y),target):
            raise ValueError("prediction support changed")
        if not (np.all((x[target]>=0)&(x[target]<=1)) and np.all((y[target]>=0)&(y[target]<=1))):
            raise ValueError("score domain")
        r[name]=weighted_diff(x,y,target,2)
        r[name+"_matched"]=weighted_diff(x,y,common&target,2)
        if r[name+"_matched"]["gate"]!=r["sample"]["gate"]:
            raise ValueError("matched support")
    if r["reference_lower"]["gate"]!=r["reference_upper"]["gate"]:
        raise ValueError("bound support")
    if r["reference_lower"]["gate"] and r["reference_lower"]["delta"]>r["reference_upper"]["delta"]+1e-12:
        raise ValueError("bound inversion")
    return r
