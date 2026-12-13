"""Season/UTC-hour support of a fixed observed fog contrast.

A calendar diagnostic, not insect exposure, phenology or continuous fog duration.
"""
import numpy as np
from kiri.fog_observation_support import COMMON,common_contrast

WINDOWS=("annual","apr_sep","oct_mar","apr_sep_00utc","apr_sep_06utc",
         "apr_sep_12utc","apr_sep_18utc")

def mask_for(name):
    warm=np.asarray(COMMON.month.isin(range(4,10)),bool)
    if name=="annual":return np.ones(len(COMMON),bool)
    if name=="apr_sep":return warm
    if name=="oct_mar":return ~warm
    if name.startswith("apr_sep_") and name in WINDOWS:
        return warm&(np.asarray(COMMON.hour)==int(name[8:10]))
    raise ValueError("unknown window")

def matched_window(high,low,name):
    z=np.asarray([high,low],float)
    if z.shape!=(2,len(COMMON)):raise ValueError("calendar shape")
    known=np.isfinite(z)
    if np.isinf(z).any() or not np.isin(z[known],[0.,1.]).all():raise ValueError("binary labels")
    mask=mask_for(name)
    ok=known.all(axis=0)&mask
    strata=[]
    for h in (0,6,12,18):
        x=mask&(np.asarray(COMMON.hour)==h)
        if x.any():strata.append(float(ok[x].mean()))
    for months in ((12,1,2),(3,4,5),(6,7,8),(9,10,11)):
        x=mask&np.asarray(COMMON.month.isin(months))
        if x.any():strata.append(float(ok[x].mean()))
    n=int(ok.sum());planned=int(mask.sum())
    cov=n/planned
    supported=bool(cov>=.8 and min(strata)>=.75)
    r=dict(planned=planned,common_slots=n,coverage=float(cov),
           min_stratum=float(min(strata)),supported=supported,
           high_positive=int(z[0,ok].sum()),low_positive=int(z[1,ok].sum()),
           contrast=float((z[0,ok]-z[1,ok]).mean()) if supported else None)
    if name=="annual":
        old=common_contrast(z,[1,-1])
        if old["supported"]!=supported or old["common_slots"]!=n or not np.isclose(old["min_stratum"],r["min_stratum"]):
            raise ValueError("V0.26 annual support replay")
        if supported and not np.isclose(old["contrast"],r["contrast"],atol=1e-12):raise ValueError("annual contrast replay")
    return r

def phase_pair(arrays):
    """Four frozen calendar years; equal annual weights in each phase."""
    if len(arrays)!=4:raise ValueError("four years required")
    rows={name:[matched_window(h,l,name) for h,l in arrays] for name in WINDOWS}
    for i in range(4):
        a,w,c=(rows[k][i] for k in ("annual","apr_sep","oct_mar"))
        for col in ("planned","common_slots","high_positive","low_positive"):
            if a[col]!=w[col]+c[col]:raise ValueError("seasonal partition identity")
        for col in ("planned","common_slots","high_positive","low_positive"):
            if w[col]!=sum(rows[k][i][col] for k in WINDOWS[3:]):
                raise ValueError("UTC-hour partition identity")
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
            high_positive=sum(x["high_positive"] for x in r),low_positive=sum(x["low_positive"] for x in r),
            min_coverage=min(x["coverage"] for x in r),min_stratum=min(x["min_stratum"] for x in r),
            years_supported=sum(x["supported"] for x in r)))
    return out
