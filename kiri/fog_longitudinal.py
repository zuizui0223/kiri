"""Unbalanced longitudinal differences with genuinely observed endpoints.

Separate estimand from complete four-year and spatial occurrence screens.
Training and validation years are disjoint; the 2020->2021 bridge is excluded.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

YEARS=tuple(range(2015,2025))
TRAIN=tuple(range(2016,2021))
TEST=(2022,2023,2024)
TRANSITIONS=TRAIN+TEST
X=["dt","dr","df"]
MIN_YEAR_STATIONS=8
MIN_YEAR_BLOCKS=4
MIN_PHASE_STATIONS=12
MIN_PHASE_BLOCKS=6
MIN_YEARS=3
MIN_OVERLAP=.70

def consecutive(records,keys):
    """One valid observed value per entity and year, never impute zero."""
    fields=list(keys)+["year","value"]
    q=records[fields].copy()
    if q[list(keys)+["year"]].isna().any(axis=None):raise ValueError("missing observation key")
    if q.duplicated(list(keys)+["year"]).any():raise ValueError("ambiguous observation key")
    q=q[q.year.isin(YEARS)&np.isfinite(q.value)&q.value.ge(0)].copy()
    q["value"]=np.log1p(q.value)
    old=q.rename(columns={"value":"prior"});old["year"]+=1
    a=q.merge(old,on=list(keys)+["year"],validate="one_to_one")
    a=a[a.year.isin(TRANSITIONS)].copy()
    a["delta"]=a.value-a.prior
    return a[list(keys)+["year","delta"]]

def station_changes(d,min_sites=1):
    if d.duplicated(["site","sp","station","year"]).any():raise ValueError("duplicate site change")
    if not np.isfinite(d.delta).all():raise ValueError("invalid biological change")
    q=d.groupby(["sp","station","year"]).agg(y=("delta","mean"),n_sites=("site","nunique")).reset_index()
    return q[q.n_sites.ge(min_sites)].copy()

def eligibility(q,years):
    """Support only; no magnitude/sign selection."""
    a=q[q.year.isin(years)].copy()
    sizes=a.groupby("year").agg(stations=("station","nunique"),blocks=("block","nunique"))
    ok=sizes.index[sizes.stations.ge(MIN_YEAR_STATIONS)&sizes.blocks.ge(MIN_YEAR_BLOCKS)]
    d=a[a.year.isin(ok)].copy()
    r=dict(years=len(ok),stations=int(d.station.nunique()),blocks=int(d.block.nunique()),rows=len(d))
    return d,r,bool(len(ok)>=MIN_YEARS and r["stations"]>=MIN_PHASE_STATIONS and r["blocks"]>=MIN_PHASE_BLOCKS)

def support(q):
    if q.duplicated(["station","year"]).any():raise ValueError("duplicate station-year")
    a,ra,oka=eligibility(q,TRAIN);b,rb,okb=eligibility(q,TEST)
    return a,b,dict(train=ra,validation=rb),bool(oka and okb)

def center(d):
    z=d.copy()
    z[X+["y"]]=z[X+["y"]]-z.groupby("year")[X+["y"]].transform("mean")
    return z

def weights(d):
    w=1/(d.groupby(["year","block"]).station.transform("size")*
         d.groupby("year").block.transform("nunique"))
    return w.to_numpy(float)/w.mean()

def fit(d,cols):
    w=weights(d)
    sc=StandardScaler().fit(d[cols],sample_weight=w)
    if (sc.var_<=1e-14).any():raise ValueError("constant_predictor")
    m=Ridge(alpha=1.).fit(sc.transform(d[cols]),d.y,sample_weight=w)
    return sc,m

def residual(d):
    w=weights(d)
    sc=StandardScaler().fit(d[X],sample_weight=w)
    z=sc.transform(d[X])
    if np.std(z[:,-1])<1e-12:return 0.
    a=np.column_stack([np.ones(len(z)),z[:,:2]])
    sw=np.sqrt(w)
    b=np.linalg.lstsq(a*sw[:,None],z[:,-1]*sw,rcond=None)[0]
    return float(np.sqrt(np.average((z[:,-1]-a@b)**2,weights=w)))

def predict(model,d,cols):
    sc,m=model
    p=pd.Series(m.predict(sc.transform(d[cols])),index=d.index)
    return (p-p.groupby(d.year).transform("mean")).to_numpy(float)

def screen(q):
    r=dict(sp=str(q.sp.iloc[0]),status="blocked",reason="")
    if not np.isfinite(q[X+["y"]]).all(axis=None):raise ValueError("nonfinite change")
    a,b,s,ok=support(q);r.update(s)
    if not ok:return dict(r,reason="insufficient_year_station_blocks")
    before=b.groupby("year").size()
    b=b[((b[X]>=a[X].min())&(b[X]<=a[X].max())).all(axis=1)].copy()
    cov=b.groupby("year").size().reindex(before.index,fill_value=0)/before
    r["overlap_by_year"]={str(k):float(v) for k,v in cov.items()}
    b,rb,ok=eligibility(b,TEST);r["validation_after_overlap"]=rb
    if not ok or (cov<MIN_OVERLAP).any():return dict(r,reason="insufficient_temporal_overlap")
    a=center(a);b=center(b)
    sr=[residual(a),residual(b)];r["residual_fog_sd"]=sr
    if min(sr)<.2:return dict(r,reason="fog_not_separable")
    if min(float(a.y.std()),float(b.y.std()))<1e-8:return dict(r,reason="constant_biological_change")
    try:
        m0=fit(a,X[:2]);m1=fit(a,X);m2=fit(b,X)
    except ValueError as e:return dict(r,reason=str(e))
    p0=predict(m0,b,X[:2]);p1=predict(m1,b,X)
    y=b.y.to_numpy(float)
    t=b.assign(gain=(y-p0)**2-(y-p1)**2,total=y*y-(y-p1)**2)
    z=t.groupby(["year","block"])[["gain","total"]].mean()
    byyear=z.groupby("year").mean()
    byblock=z.groupby("block").mean()
    b0=float(m1[1].coef_[-1]);b1=float(m2[1].coef_[-1])
    sign=1 if min(b0,b1)>=.02 else -1 if max(b0,b1)<=-.02 else 0
    mean=float(byyear.gain.mean());total=float(byyear.total.mean())
    median=float(byblock.gain.median());nplus=int((byblock.gain>0).sum())
    yplus=int((byyear.gain>0).sum())
    r.update(status="tested",reason="",beta_discovery=b0,beta_validation_refit=b1,direction=sign,
        mean_year_block_gain=mean,total_gain_vs_centered_zero=total,
        median_block_gain=median,blocks_improved=nplus,blocks_tested=len(byblock),
        years_improved=yplus,years_tested=len(byyear),
        yearly_gain={str(k):float(v) for k,v in byyear.gain.items()},
        longitudinal_relative_signal=bool(sign and mean>0 and total>0 and median>0 and
            nplus>len(byblock)/2 and yplus>len(byyear)/2))
    return r
