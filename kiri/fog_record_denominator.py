"""Paired recording-denominator diagnostic, not abundance or occupancy."""
import numpy as np
import pandas as pd

FOCUS=("Aphantopus hyperantus","Maniola jurtina")
MIN_INCIDENCES=20
MIN_DAYS=10

def contrast(table,pairs,group,sp,period,window):
    """Same frozen station pairs and calendar; no rematching.

    n = focal species-observer-day incidences; total = group species-
    observer-day incidences; days = distinct group observer-days.
    n/total=(n/days)/(total/days). Counts are not populations.
    """
    q=table[table.group.eq(group)&table.sp.eq(sp)&table.period.eq(period)&table.window.eq(window)].copy()
    if q.station.duplicated().any():raise ValueError("duplicate station aggregates")
    if not (q.n.between(0,q.total)&q.n.le(q.days)&q.days.le(q.total)).all():
        raise ValueError("invalid incidence denominators")
    q=q.set_index("station")
    a=q.reindex(pairs.high);b=q.reindex(pairs.low)
    ok=(a.total.ge(MIN_INCIDENCES)&a.days.ge(MIN_DAYS)).to_numpy()&(b.total.ge(MIN_INCIDENCES)&b.days.ge(MIN_DAYS)).to_numpy()
    a=a.iloc[ok].copy();b=b.iloc[ok].copy()
    r=dict(group=group,sp=sp,period=period,window=window,weather_pairs=len(pairs),record_supported_pairs=len(a))
    if not len(a):return dict(r,status="blocked",reason="no_record_supported_pairs")
    av=a[["n","total","days"]].to_numpy(float);bv=b[["n","total","days"]].to_numpy(float)
    def stat(x):
        return dict(mean=float(np.mean(x)),median=float(np.median(x)),positive=int((x>0).sum()),negative=int((x<0).sum()))
    r.update(status="tested" if len(a)==len(pairs) else "partial_support",
        reason="" if len(a)==len(pairs) else "some_frozen_pairs_unsupported",
        share_difference=stat(av[:,0]/av[:,1]-bv[:,0]/bv[:,1]),
        recorder_day_difference=stat(av[:,0]/av[:,2]-bv[:,0]/bv[:,2]),
        total_per_recorder_day_difference=stat(av[:,1]/av[:,2]-bv[:,1]/bv[:,2]))
    pos=(av[:,0]>0)&(bv[:,0]>0)
    r["positive_focal_both_pairs"]=int(pos.sum())
    if pos.any():
        x,y=av[pos],bv[pos]
        ds=np.log(x[:,0]/x[:,1])-np.log(y[:,0]/y[:,1])
        dn=np.log(x[:,0]/x[:,2])-np.log(y[:,0]/y[:,2])
        dd=np.log(x[:,1]/x[:,2])-np.log(y[:,1]/y[:,2])
        if not np.allclose(ds,dn-dd,atol=1e-12):raise ValueError("decomposition")
        r["log_decomposition"]=dict(share=stat(ds),focal_per_recorder_day=stat(dn),background_per_recorder_day=stat(dd),
            positive_share_negative_focal=int(((ds>0)&(dn<0)).sum()),
            negative_share_positive_focal=int(((ds<0)&(dn>0)).sum()))
    else:r["log_decomposition"]=None
    return r
