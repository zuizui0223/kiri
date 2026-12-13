"""Fixed cross-year spatial exposure transfer; no target-year fitting."""
import numpy as np
from kiri.exposure_climate_cv import fit_predict,zone_gain,MIN_SITES,MIN_ZONES
from kiri.temporal_exposure import rate_metrics

def transfer(train,test,target,models,exclude_zone):
    if train.STATION.duplicated().any() or test.STATION.duplicated().any() or set(train.STATION)&set(test.STATION):
        raise ValueError("station overlap")
    if set(train.block)&set(test.block):raise ValueError("block overlap")
    fs=sorted(set(f for v in models.values() for f in v))
    for d in (train,test):
        if not np.isfinite(d[fs+[target]].to_numpy(float)).all() or not d[target].between(0,1).all():
            raise ValueError("invalid common site frame")
    r=dict(train_sites=len(train),test_sites=len(test),train_zones=int(train.zone.nunique()),
           test_zones=int(test.zone.nunique()),train_positive_sites=int(train[target].gt(0).sum()),
           test_positive_sites=int(test[target].gt(0).sum()),exclude_target_zone=exclude_zone,gate=False)
    q=test.copy()
    if min(len(train),len(test))<MIN_SITES or min(r["train_zones"],r["test_zones"])<MIN_ZONES or min(r["train_positive_sites"],r["test_positive_sites"])<5:
        return r,q
    for m in ["constant",*models]:q["pred_"+m]=np.nan
    groups=list(q.groupby("zone",sort=True)) if exclude_zone else [("all",q)]
    for zone,g in groups:
        a=train[train.zone.ne(zone)] if exclude_zone else train
        if len(a)<20 or a[target].gt(0).sum()<5:raise ValueError("insufficient source support")
        q.loc[g.index,"pred_constant"]=float(a[target].mean())
        for name,fields in models.items():
            q.loc[g.index,"pred_"+name]=fit_predict(a[fields],a[target],g[fields])
    names=["constant",*models]
    if not np.isfinite(q[["pred_"+m for m in names]].to_numpy(float)).all():raise ValueError("incomplete predictions")
    y=q[target].to_numpy(float)
    r["gate"]=True;r["models"]={m:rate_metrics(y,q["pred_"+m]) for m in names}
    r["contrasts"]={}
    for a,b in [("basic","rich"),("rich","rich_baseline_fog"),("rich","rich_temporal_fog"),("rich_baseline_fog","rich_temporal_fog"),("rich_temporal_fog","rich_all_temporal")]:
        if a in models and b in models:r["contrasts"][a+"__"+b]=zone_gain(y,q["pred_"+a],q["pred_"+b],q.zone)
    return r,q
