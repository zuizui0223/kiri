"""Frozen observer-string-disjoint sensitivity for V0.14 pair contrasts.

No organism absence inferred. New strings are not proof of new people.
"""
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import support_pairs,matrix,validate_counts,MIN_PAIRS,MIN_DELTA,MIN_FOCAL_HIST,MIN_FOCAL_NEW

def project(x,h,ph,same,exclude_pair):
    if exclude_pair:
        rows=[]
        for j,k in enumerate(same.pair_id):
            v=h[ph.pair_id.ne(k).to_numpy()].mean(axis=0)
            norm=np.linalg.norm(v)
            rows.append(float(x[j]@(v/norm)) if norm>1e-12 else 0.)
        return np.asarray(rows)
    v=h.mean(axis=0);norm=np.linalg.norm(v)
    return x@(v/norm) if norm>1e-12 else np.zeros(len(x))

def summarize(p):
    return dict(mean=float(p.mean()),median=float(np.median(p)),positive_pairs=int((p>0).sum()),
        pairs=len(p),positive=bool(p.mean()>0 and np.median(p)>0 and (p>0).sum()>len(p)/2))

def audit(p,hist,all_new,subset,prior):
    for x in (hist,all_new,subset):validate_counts(x)
    # Exact historical classes from the archived V0.14 result table; not
    # selected again on the new observer subset.
    if prior.sp.duplicated().any():raise ValueError("duplicate frozen species")
    classes=prior.sp.astype(str).tolist()
    if len(classes)<3:raise ValueError("missing historical classes")
    ph=support_pairs(p,hist);pn=support_pairs(p,all_new)
    base=ph[ph.pair_id.isin(pn.pair_id)]
    ps=support_pairs(p,subset);same=base[base.pair_id.isin(ps.pair_id)]
    r=dict(status="blocked",reason="",historical_pairs=len(ph),original_common_pairs=len(base),
        subset_common_pairs=len(same),subset_records=int(subset.n.sum()),all_new_records=int(all_new.n.sum()),
        old_candidates=int(prior.replicated_pair_share_signal.eq(True).sum()))
    if len(same)<MIN_PAIRS:return dict(r,reason="insufficient_observer_subset_pairs"),[]
    h,_=matrix(ph,hist,classes)
    x0,i0=matrix(same,hist,classes)
    xall,_=matrix(same,all_new,classes)
    x,i1=matrix(same,subset,classes)
    h=h[:,:-1];x0=x0[:,:-1];xall=xall[:,:-1];x=x[:,:-1]
    f=summarize(project(x,h,ph,same,False));loo=summarize(project(x,h,ph,same,True))
    fa=summarize(project(xall,h,ph,same,False));la=summarize(project(xall,h,ph,same,True))
    r.update(status="tested",reason="",all_new_same_pairs=fa,all_new_pair_excluded=la,
        subset_projection=f,subset_pair_excluded=loo)
    rows=[]
    for i,z in enumerate(classes):
        if not bool(prior.replicated_pair_share_signal.iloc[i]):continue
        dr=int(prior.direction.iloc[i])
        a=float(x0[:,i].mean());b=float(x[:,i].mean())
        n0=int(i0[:,i].sum());n1=int(i1[:,i].sum())
        votes0=int((dr*x0[:,i]>0).sum());votes1=int((dr*x[:,i]>0).sum())
        supported=n0>=MIN_FOCAL_HIST and n1>=MIN_FOCAL_NEW
        same_sign=bool(dr*a>0 and dr*b>0)
        passed=bool(supported and dr*a>=MIN_DELTA and dr*b>=MIN_DELTA and
            votes0>n0/2 and votes1>n1/2 and f["positive"] and loo["positive"])
        rows.append(dict(sp=z,original_direction=dr,historical_mean=a,
            all_new_same_pairs_mean=float(xall[:,i].mean()),subset_mean=b,
            historical_informative_pairs=n0,subset_informative_pairs=n1,
            same_sign=same_sign,retained=passed,focal_supported=bool(supported)))
    r.update(frozen_candidate_rows=len(rows),focal_supported=sum(x["focal_supported"] for x in rows),
        same_sign=sum(x["same_sign"] for x in rows),retained=sum(x["retained"] for x in rows))
    return r,rows
