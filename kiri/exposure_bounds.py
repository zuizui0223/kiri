"""Partial-identification accounting for incomplete sampled fog scores.

Bounds hold conditional on the supplied supported probabilities being fixed.
They are not calibration intervals, physical error bounds or annual fog hours.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def rank_rho(a,b):
    a,b=np.asarray(a,float),np.asarray(b,float)
    m=np.isfinite(a)&np.isfinite(b)
    a,b=a[m],b[m]
    if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return None
    return float(spearmanr(a,b).statistic)

def summarize_stations(d):
    """One row per scheduled station-slot, including unreported slots.

    p may exist outside environmental support; only supported p contributes
    to the bounded score. Fog labels can be missing independently.
    """
    if d.duplicated(["STATION","slot"]).any() or d.STATION.isna().any():raise ValueError("duplicate or missing station-slot")
    q=d.copy()
    y=q.fog.to_numpy(float);p=q.p.to_numpy(float)
    if np.any(np.isinf(y)) or not np.isin(y[np.isfinite(y)],[0.,1.]).all():raise ValueError("invalid observed label")
    if np.any(np.isinf(p)) or np.any(np.isfinite(p)&((p<0)|(p>1))):raise ValueError("invalid probability")
    ok=q.supported.eq(True).to_numpy()
    if np.any(ok&~np.isfinite(p)):raise ValueError("supported prediction missing")
    known=np.isfinite(y);has=np.isfinite(p);common=ok&known
    q["label_known"]=known.astype(int);q["model_available"]=has.astype(int)
    q["score_supported"]=ok.astype(int);q["fg"]=np.where(known,y,0.)
    q["p_sum"]=np.where(ok,p,0.);q["raw_sum"]=np.where(has,p,0.)
    q["common"]=common.astype(int);q["common_fg"]=np.where(common,y,0.)
    q["common_p"]=np.where(common,p,0.)
    s=q.groupby("STATION",sort=True).agg(n=("slot","size"),n_known=("label_known","sum"),
       n_model=("model_available","sum"),n_supported=("score_supported","sum"),fg=("fg","sum"),
       score_sum=("p_sum","sum"),raw_sum=("raw_sum","sum"),n_common=("common","sum"),
       common_fg=("common_fg","sum"),common_p=("common_p","sum")).reset_index()
    s["observed_coverage"]=s.n_known/s.n
    s["model_coverage"]=s.n_model/s.n
    s["support_coverage"]=s.n_supported/s.n
    s["unresolved_fraction"]=1-s.support_coverage
    s["observed_known_mean"]=s.fg/s.n_known.replace(0,np.nan)
    s["observed_lower"]=s.fg/s.n
    s["observed_upper"]=(s.fg+s.n-s.n_known)/s.n
    s["score_raw_available_mean"]=s.raw_sum/s.n_model.replace(0,np.nan)
    s["score_supported_mean"]=s.score_sum/s.n_supported.replace(0,np.nan)
    s["score_lower"]=s.score_sum/s.n
    s["score_upper"]=(s.score_sum+s.n-s.n_supported)/s.n
    s["common_observed_mean"]=s.common_fg/s.n_common.replace(0,np.nan)
    s["common_predicted_mean"]=s.common_p/s.n_common.replace(0,np.nan)
    for a,b in [("observed_lower","observed_upper"),("score_lower","score_upper")]:
        if not ((s[a]>=-1e-12)&(s[b]<=1+1e-12)&(s[a]<=s[b]+1e-12)).all():raise RuntimeError("bounds identity")
    return s

def compare_ranks(s):
    """All unordered site pairs. Disjoint intervals imply an invariant direction.
    Overlap, including ties, is unresolved rather than a failed prediction.
    """
    a,b=np.triu_indices(len(s),k=1)
    def direction(lo,hi):
        x=s[lo].to_numpy(float);y=s[hi].to_numpy(float)
        return np.where(x[a]>y[b]+1e-12,1,np.where(x[b]>y[a]+1e-12,-1,0))
    p=direction("score_lower","score_upper");o=direction("observed_lower","observed_upper")
    joint=(p!=0)&(o!=0)
    return dict(site_pairs=len(a),score_order_identified=int((p!=0).sum()),
        observed_order_identified=int((o!=0).sum()),joint_order_identified=int(joint.sum()),
        concordant_joint=int((joint&(p==o)).sum()),
        joint_concordance=float((p[joint]==o[joint]).mean()) if joint.any() else None)

def summarize(s):
    n=int(s.n.sum());known=int(s.n_known.sum());supported=int(s.n_supported.sum())
    if not n:return {"stations":0,"slots":0}
    g=s[s.n_known>=30].copy()
    # This fixed subset is for observed-rate diagnostics only. Do not omit
    # other stations from planned calendar support/bounds summaries.
    v=g[g.n_common>=30].copy()
    r=dict(stations=len(s),slots=n,known_labels=known,supported_scores=supported,
      stations_no_known_label=int(s.n_known.eq(0).sum()),stations_no_supported_score=int(s.n_supported.eq(0).sum()),
      pooled_observed_coverage=known/n,pooled_score_coverage=supported/n,
      pooled_score_lower=float(s.score_sum.sum()/n),pooled_score_upper=float((s.score_sum.sum()+n-supported)/n),
      pooled_observed_lower=float(s.fg.sum()/n),pooled_observed_upper=float((s.fg.sum()+n-known)/n),
      median_station_bound_width=float(s.unresolved_fraction.median()),
      stations_support_ge90=int(s.support_coverage.ge(.9).sum()),
      stations_support_ge99=int(s.support_coverage.ge(.99).sum()),
      order_all=compare_ranks(s),order_known_ge30=compare_ranks(g),
      rate_diagnostics=dict(stations_known_ge30=len(g),stations_common_ge30=len(v),
          raw_mean_vs_known_observed_rho=rank_rho(g.score_raw_available_mean,g.observed_known_mean),
          supported_mean_vs_known_observed_rho=rank_rho(g.score_supported_mean,g.observed_known_mean),
          support_coverage_vs_known_observed_rho=rank_rho(g.support_coverage,g.observed_known_mean),
          same_supported_slots_rho=rank_rho(v.common_predicted_mean,v.common_observed_mean),
          observed_supported_minus_all_equal_station=float((v.common_observed_mean-v.observed_known_mean).mean()) if len(v) else None))
    return r
