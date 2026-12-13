"""V0.24 geographic holdout of the frozen V0.23 anomaly family.

No candidate re-selection; late outcomes never train fold predictors.
Retrospective centered spatial contrasts, not absolute forecasting.
"""
import numpy as np
import pandas as pd
from kiri.fog_longitudinal import X,TRAIN,TEST,MIN_OVERLAP,support,eligibility,center,residual,fit
from kiri.fog_longitudinal_anomaly import overlap

def fold(a,b,block):
    # All historical rows from the evaluation 2-degree block are excluded.
    tr,info,ok=eligibility(a.loc[a.block.ne(block)].copy(),TRAIN)
    if not ok:return None,"insufficient_training_support"
    tr=center(tr)
    if residual(tr)<.2:return None,"fog_not_separable"
    if float(tr.y.std())<1e-8:return None,"constant_biological_change"
    target=b.loc[b.block.eq(block)].copy()
    keep,_,_=overlap(tr,target)
    target=target.loc[keep].copy()
    if target.empty:return None,"no_fold_overlap"
    try:
        m0=fit(tr,X[:2]);m1=fit(tr,X)
    except ValueError as e:return None,str(e)
    for c,m,cols in (("p0",m0,X[:2]),("p1",m1,X)):
        sc,reg=m
        target[c]=reg.predict(sc.transform(target[cols]))
    return target.assign(fold_beta=float(m1[1].coef_[-1])),""

def scores(t,p0,p1):
    # Center only after pooling the disjoint held-out predictions for a year.
    y=t.y-t.groupby("year").y.transform("mean")
    x0=p0-p0.groupby(t.year).transform("mean")
    x1=p1-p1.groupby(t.year).transform("mean")
    z=t.assign(gain=(y-x0)**2-(y-x1)**2,total=y*y-(y-x1)**2).groupby(["year","block"])[["gain","total"]].mean()
    byyear=z.groupby("year").mean()
    byblock=z.groupby("block").mean()
    return dict(mean_gain=float(byyear.gain.mean()),total_gain_vs_centered_zero=float(byyear.total.mean()),
        median_block_gain=float(byblock.gain.median()),blocks_improved=int((byblock.gain>0).sum()),
        blocks_tested=len(byblock),years_improved=int((byyear.gain>0).sum()),years_tested=len(byyear),
        yearly_gain={str(k):float(v) for k,v in byyear.gain.items()})

def positive(r):
    return bool(r["mean_gain"]>0 and r["total_gain_vs_centered_zero"]>0 and
        r["median_block_gain"]>0 and r["blocks_improved"]>r["blocks_tested"]/2 and
        r["years_improved"]>r["years_tested"]/2)

def audit(q,prior):
    r=dict(status="blocked",reason="",v023_signal=bool(prior["longitudinal_anomaly_signal"]))
    a,b,info,ok=support(q)
    if not ok:raise ValueError("frozen V0.23 tested support changed")
    # V0.23 anomaly reference uses all eligible late rows within each year,
    # with known predictor means, not late outcomes for fitting.
    ac=center(a);bc=center(b)
    keep,_,_=overlap(ac,bc)
    bc,_,ok=eligibility(bc.loc[keep].copy(),TEST)
    if not ok:raise ValueError("frozen V0.23 overlap changed")
    den=bc.groupby("year").size()
    folds=[];reasons={};betas={}
    for block in sorted(bc.block.unique()):
        t,reason=fold(a,bc,block)
        if t is None:reasons[str(block)]=reason
        else:
            folds.append(t)
            betas[str(block)]=float(t.fold_beta.iloc[0])
    r.update(fold_reasons=reasons,fold_betas=betas,n_folds=len(folds),
        original_late_rows=len(bc))
    if not folds:return dict(r,reason="no_geographic_fold_support")
    t=pd.concat(folds,ignore_index=True)
    if t.duplicated(["station","year"]).any():raise ValueError("duplicate held-out keys")
    cov=t.groupby("year").size().reindex(den.index,fill_value=0)/den
    t,info,ok=eligibility(t,TEST)
    r.update(fold_overlap_by_year={str(k):float(v) for k,v in cov.items()},heldout=info)
    if not ok or (cov<MIN_OVERLAP).any():return dict(r,reason="insufficient_geographic_overlap")
    if residual(center(t))<.2:return dict(r,reason="heldout_fog_not_separable")
    # Full historical fit for comparison on exactly the same OOF support.
    f0=fit(ac,X[:2]);f1=fit(ac,X)
    z0=pd.Series(f0[1].predict(f0[0].transform(t[X[:2]])),index=t.index)
    z1=pd.Series(f1[1].predict(f1[0].transform(t[X])),index=t.index)
    full=scores(t,z0,z1);held=scores(t,t.p0,t.p1)
    sign=int(prior["direction"])
    fb=np.asarray(list(betas.values()))
    r.update(status="tested",reason="",full_fit_same_support=full,geographic_holdout=held,
        full_fit_mean_gain=full["mean_gain"],holdout_mean_gain=held["mean_gain"],
        fold_beta_min=float(fb.min()),fold_beta_max=float(fb.max()),
        all_fold_betas_same_sign=bool(sign!=0 and (sign*fb>0).all()),
        heldout_positive=positive(held),
        frozen_signal_retained=bool(r["v023_signal"] and positive(held) and sign!=0 and
             (sign*fb>0).sum()>len(fb)/2))
    return r
