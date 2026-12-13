"""Sensitivity aligned to a within-year centered prediction target.

V0.22 raw-range gates remain unchanged. This separate post-diagnostic
estimand tests relative spatial anomalies, not absolute temporal transfer.
"""
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import (X,TRAIN,TEST,MIN_OVERLAP,support,eligibility,
    center,residual,fit,predict)

def overlap(a,b):
    ok=(b[X]>=a[X].min())&(b[X]<=a[X].max())
    q=ok.assign(year=b.year)
    allok=ok.all(axis=1)
    return allok, {str(k):float(v) for k,v in allok.groupby(b.year).mean().items()}, {
        str(k):{c:float(v[c]) for c in X} for k,v in q.groupby("year")[X].mean().iterrows()}

def screen_anomaly(q):
    r=dict(sp=str(q.sp.iloc[0]),status="blocked",reason="")
    if not np.isfinite(q[X+["y"]]).all(axis=None):raise ValueError("nonfinite change")
    a,b,s,ok=support(q);r.update(s)
    if not ok:return dict(r,reason="insufficient_year_station_blocks")
    _,raw,raw_var=overlap(a,b)
    r.update(raw_overlap_by_year=raw,raw_variable_overlap_by_year=raw_var)
    # Reference means fixed on all phase-eligible station rows within each
    # year for this species, before overlap filtering. No outcome-dependent
    # selection. A different year mean is permitted by this anomaly estimand.
    a=center(a);b=center(b)
    keep,cov,byvar=overlap(a,b)
    r.update(anomaly_overlap_by_year=cov,anomaly_variable_overlap_by_year=byvar)
    b,rb,ok=eligibility(b.loc[keep].copy(),TEST);r["validation_after_overlap"]=rb
    if not ok or any(v<MIN_OVERLAP for v in cov.values()):
        return dict(r,reason="insufficient_anomaly_overlap")
    # The frozen predictor anomalies are retained for prediction. On the
    # evaluation subset only, subtract the outcome and prediction year means
    # so the target is relative station differences, NOT forecasting absolute
    # abundance change. The validation-only slope check is fit on within-
    # subset centered predictors to remove any year-specific selection shift.
    b_refit=center(b)
    sr=[residual(a),residual(b_refit)];r["residual_fog_sd"]=sr
    if min(sr)<.2:return dict(r,reason="fog_not_separable")
    if min(float(a.y.std()),float(b_refit.y.std()))<1e-8:return dict(r,reason="constant_biological_change")
    try:
        m0=fit(a,X[:2]);m1=fit(a,X);m2=fit(b_refit,X)
    except ValueError as e:return dict(r,reason=str(e))
    p0=predict(m0,b,X[:2]);p1=predict(m1,b,X)
    y=b_refit.y.to_numpy(float)
    t=b.assign(gain=(y-p0)**2-(y-p1)**2,total=y*y-(y-p1)**2)
    z=t.groupby(["year","block"])[["gain","total"]].mean()
    byyear=z.groupby("year").mean();byblock=z.groupby("block").mean()
    b0=float(m1[1].coef_[-1]);b1=float(m2[1].coef_[-1])
    sign=1 if min(b0,b1)>=.02 else -1 if max(b0,b1)<=-.02 else 0
    mean=float(byyear.gain.mean());total=float(byyear.total.mean())
    median=float(byblock.gain.median());nplus=int((byblock.gain>0).sum())
    yplus=int((byyear.gain>0).sum())
    # Discovery-year deletion diagnostic. Report, but do not use to change
    # the frozen candidate gate or claim independent evidence.
    loo=[]
    for yr in sorted(a.year.unique()):
        try:loo.append(float(fit(a[a.year.ne(yr)],X)[1].coef_[-1]))
        except ValueError:loo.append(None)
    r.update(status="tested",reason="",beta_discovery=b0,beta_validation_refit=b1,direction=sign,
        mean_year_block_gain=mean,total_gain_vs_centered_zero=total,
        median_block_gain=median,blocks_improved=nplus,blocks_tested=len(byblock),
        years_improved=yplus,years_tested=len(byyear),
        yearly_gain={str(k):float(v) for k,v in byyear.gain.items()},
        discovery_year_deletion_betas=loo,
        all_discovery_deletions_same_sign=bool(sign and all(v is not None and sign*v>0 for v in loo)),
        longitudinal_anomaly_signal=bool(sign and mean>0 and total>0 and median>0 and
            nplus>len(byblock)/2 and yplus>len(byyear)/2))
    return r
