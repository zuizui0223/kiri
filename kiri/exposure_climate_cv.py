"""Leave-geographic-zone-out comparison of site exposure predictors.

Equal-site regression on square-root rates with fixed ridge penalty. This
is a diagnostic for incremental spatial information, not an ecology model.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from kiri.temporal_exposure import rate_metrics,rho

ALPHA=10.
MIN_SITES=30
MIN_ZONES=5

def fit_predict(x,y,xt):
    x,y,xt=np.asarray(x,float),np.asarray(y,float),np.asarray(xt,float)
    if x.ndim!=2 or xt.ndim!=2 or x.shape[1]!=xt.shape[1] or y.shape!=(len(x),) or not len(x):
        raise ValueError("array shape")
    if any(not np.isfinite(a).all() for a in (x,y,xt)) or np.any((y<0)|(y>1)):
        raise ValueError("nonfinite or invalid rate")
    m=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
    m.fit(x,np.sqrt(y))
    return np.clip(m.predict(xt),0,1)**2

def zone_gain(y,a,b,zone):
    y,a,b=np.asarray(y,float),np.asarray(a,float),np.asarray(b,float)
    d=(a-y)**2-(b-y)**2
    q=pd.DataFrame({"zone":zone,"delta":d}).groupby("zone").delta.agg(["sum","size"]).to_numpy(float)
    if len(q)<MIN_ZONES:return None
    rng=np.random.default_rng(60)
    z=q[rng.integers(0,len(q),size=(1000,len(q)))].sum(axis=1)
    return dict(zones=len(q),gain=float(d.mean()),ci95=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist())

def crossfit(d,target,models):
    if d.STATION.duplicated().any() or d.zone.isna().any():raise ValueError("invalid site keys")
    names=sorted(set(f for fs in models.values() for f in fs))
    q=d.copy()
    if not np.isfinite(q[names+[target]].to_numpy(float)).all():raise ValueError("nonfinite common frame")
    y=q[target].to_numpy(float)
    if np.any((y<0)|(y>1)):raise ValueError("invalid target")
    report=dict(sites=len(q),positive_sites=int((y>0).sum()),zones=int(q.zone.nunique()),gate=False)
    if len(q)<MIN_SITES or q.zone.nunique()<MIN_ZONES or (y>0).sum()<5:return report,q
    for name in ["constant",*models]:q["pred_"+name]=np.nan
    for zone in sorted(q.zone.unique()):
        test=q.zone.eq(zone);train=~test
        if train.sum()<20 or q.loc[train,target].gt(0).sum()<5:raise ValueError("insufficient training zone support")
        q.loc[test,"pred_constant"]=q.loc[train,target].mean()
        for name,fs in models.items():
            q.loc[test,"pred_"+name]=fit_predict(q.loc[train,fs],q.loc[train,target],q.loc[test,fs])
    predcols=["pred_"+name for name in ["constant",*models]]
    if not np.isfinite(q[predcols].to_numpy(float)).all():raise ValueError("incomplete OOF")
    report["gate"]=True
    report["models"]={name:rate_metrics(y,q["pred_"+name]) for name in ["constant",*models]}
    report["contrasts"]={}
    for a,b in [("basic","rich"),("rich","rich_baseline_fog"),("rich","rich_temporal_fog"),("rich_baseline_fog","rich_temporal_fog"),("rich_temporal_fog","rich_all_temporal")]:
        if a in models and b in models:
            report["contrasts"][a+"__"+b]=zone_gain(y,q["pred_"+a],q["pred_"+b],q.zone.to_numpy())
    return report,q
