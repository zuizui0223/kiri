"""Chronic spatial abundance-index contrast, fixed survey sites and decades."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BASE=["temperature","log_precip","elevation","lat","lon","log_length"]
X=BASE+["fog"]
MIN_STATIONS=12
MIN_BLOCKS=6

def phase_records(d,scope,minimum):
    q=d[d.year.between(2015,2024)].copy()
    if q.duplicated(["site","sp","year"]).any():raise ValueError("duplicate annual record")
    q=q[np.isfinite(q.value)&q.value.ge(0)].copy()
    if scope=="multispecies_transect_like":
        n=q.groupby(["site","year"]).sp.transform("nunique")
        q=q[n.ge(10)].copy()
    q["phase"]=np.where(q.year.le(2020),"early","late")
    n=q.groupby(["site","sp","phase"]).year.nunique().unstack(fill_value=0).reindex(columns=["early","late"],fill_value=0)
    required=(6,4) if minimum=="complete" else (3,3)
    ids=n[n.early.ge(required[0])&n.late.ge(required[1])].reset_index()[["site","sp"]]
    q=q.merge(ids,on=["site","sp"],validate="many_to_one")
    q["log_index"]=np.log1p(q.value)
    # Same site roster in both phases, equal weighting over valid annual
    # indices within each site. Calendar composition may still differ.
    a=q.groupby(["site","sp","phase"]).log_index.mean().unstack().reindex(columns=["early","late"]).reset_index()
    return a

def supported(q):
    return len(q)>=MIN_STATIONS and q.block.nunique()>=MIN_BLOCKS

def weights(q):
    w=1/q.groupby("block").station.transform("size")
    return w.to_numpy()/w.mean()

def fit(q,cols):
    w=weights(q)
    sc=StandardScaler().fit(q[cols],sample_weight=w)
    if (sc.var_<=1e-14).any():raise ValueError("constant_predictor")
    m=Ridge(alpha=1).fit(sc.transform(q[cols]),q.y,sample_weight=w)
    return sc,m

def residual(q):
    z=StandardScaler().fit_transform(q[X])
    a=np.column_stack([np.ones(len(z)),z[:,:-1]])
    return float(np.std(z[:,-1]-a@np.linalg.lstsq(a,z[:,-1],rcond=None)[0]))

def screen(g):
    q=g.copy()
    r=dict(sp=str(q.sp.iloc[0]),stations=len(q),blocks=int(q.block.nunique()),status="blocked",reason="")
    if q.station.duplicated().any():raise ValueError("station keys")
    if not supported(q):return dict(r,reason="insufficient_station_blocks")
    a=q.assign(fog=q.fog_early,y=q.early);b=q.assign(fog=q.fog_late,y=q.late)
    # No historical response from the evaluation block enters training.
    pred=[];coeff=[]
    for block in sorted(q.block.unique()):
        tr=a[a.block.ne(block)];te=b[b.block.eq(block)].copy()
        if not supported(tr) or residual(tr)<.2:continue
        keep=((te[X]>=tr[X].min())&(te[X]<=tr[X].max())).all(axis=1)
        te=te[keep].copy()
        if te.empty:continue
        try:
            m0=fit(tr,BASE);m1=fit(tr,X)
        except ValueError:continue
        te["p0"]=m0[1].predict(m0[0].transform(te[BASE]))
        te["p1"]=m1[1].predict(m1[0].transform(te[X]))
        coeff.append(float(m1[1].coef_[-1]));pred.append(te)
    if not pred:return dict(r,reason="no_fold_support")
    t=pd.concat(pred,ignore_index=True)
    r.update(heldout_stations=len(t),heldout_blocks=int(t.block.nunique()),overlap=len(t)/len(b))
    if not supported(t) or len(t)/len(b)<.70:return dict(r,reason="insufficient_fold_overlap")
    if residual(t)<.2:return dict(r,reason="fog_not_separable")
    try:
        e=fit(a,X);l=fit(t,X)
    except ValueError:return dict(r,reason="constant_predictor")
    # Relative spatial contrast, not absolute future population prediction.
    y=t.y-t.y.mean();p0=t.p0-t.p0.mean();p1=t.p1-t.p1.mean()
    d=t.assign(gain=(y-p0)**2-(y-p1)**2,total=y*y-(y-p1)**2).groupby("block")[["gain","total"]].mean()
    b0=float(e[1].coef_[-1]);b1=float(l[1].coef_[-1])
    sign=1 if min(b0,b1)>=.02 else -1 if max(b0,b1)<=-.02 else 0
    plus=int((d.gain>0).sum())
    r.update(status="tested",reason="",beta_early=b0,beta_late=b1,direction=sign,
        mean_gain=float(d.gain.mean()),median_gain=float(d.gain.median()),
        total_gain_vs_centered_zero=float(d.total.mean()),blocks_improved=plus,
        fold_beta_min=min(coeff),fold_beta_max=max(coeff),
        chronic_index_signal=bool(sign and d.gain.mean()>0 and d.gain.median()>0 and d.total.mean()>0
            and plus>len(d)/2 and sum(sign*v>0 for v in coeff)>len(coeff)/2))
    return r
