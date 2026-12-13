"""Exact descriptive decomposition of Brier loss and pair ranking.
Grouping uses only observed keys; estimates are not a new fitted probability.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

def auc_parts(d,p,group):
    if not d[p].between(0,1).all() or not d.fog.isin([0,1]).all() or d[group].isna().any():
        raise ValueError("invalid ranking input")
    n=int(d.fog.sum());m=len(d)-n
    if not n or not m:return {"auc":None,"within_auc":None,"between_auc":None,"within_pairs":0,"between_pairs":0,"mixed_groups":0}
    total_pairs=n*m;total_wins=float(roc_auc_score(d.fog,d[p]))*total_pairs
    w=0.;k=0;mixed=0;equal=[]
    for _,g in d.groupby(group):
        a=int(g.fog.sum());b=len(g)-a
        if not a or not b:continue
        auc=float(roc_auc_score(g.fog,g[p]))
        k+=a*b;w+=auc*a*b;mixed+=1;equal.append(auc)
    return dict(auc=total_wins/total_pairs,within_auc=w/k if k else None,
        within_auc_equal_group=float(np.mean(equal)) if k else None,
        between_auc=float(np.clip((total_wins-w)/(total_pairs-k),0,1)) if total_pairs>k else None,
        within_pairs=k,between_pairs=total_pairs-k,mixed_groups=mixed)

def brier_parts(d,p,group):
    if not d[p].between(0,1).all() or not d.fog.isin([0,1]).all() or d[group].isna().any():raise ValueError("invalid brier input")
    q=d[[group,"fog",p]].copy();q["err"]=q[p]-q.fog
    q["sq"]=q.err**2
    g=q.groupby(group).agg(n=("err","size"),mean_error=("err","mean"),brier=("sq","mean"),observed=("fog","mean"),predicted=(p,"mean"))
    g["between"]=g.mean_error**2;g["within"]=np.maximum(0.,g.brier-g.between)
    weighted=lambda k:float(np.average(g[k],weights=g.n))
    r=dict(brier=weighted("brier"),group_mean_bias_squared=weighted("between"),
           centered_error=weighted("within"),equal_group_brier=float(g.brier.mean()),groups=len(g))
    if not np.isclose(r["brier"],r["group_mean_bias_squared"]+r["centered_error"],atol=1e-12):raise RuntimeError("Brier identity")
    rho=spearmanr(g.observed,g.predicted).statistic if len(g)>2 and g.observed.nunique()>1 and g.predicted.nunique()>1 else np.nan
    r["group_mean_rank_rho"]=float(rho) if np.isfinite(rho) else None
    return r,g.reset_index()

def loss_concentration(d,p,reference):
    e=(d[p]-d.fog)**2-(d[reference]-d.fog)**2
    q=d[["STATION","fog"]].copy();q["excess"]=e
    by=q.groupby("STATION").excess.sum().sort_values(ascending=False)
    pos=by.clip(lower=0);den=float(pos.sum())
    n=max(1,int(np.ceil(.1*len(by))))
    return dict(excess_brier=float(e.mean()),fog_contribution=float(e[d.fog.eq(1)].sum()/len(d)),
        nonfog_contribution=float(e[d.fog.eq(0)].sum()/len(d)),stations_with_positive_excess=int((by>0).sum()),
        top_10pct_station_share_of_positive_excess=float(pos.head(n).sum()/den) if den else None)
