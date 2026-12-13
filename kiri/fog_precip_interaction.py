"""Exploratory relative recording composition, fog by log precipitation.
Not occupancy or physiology. Discovery classes, fixed held-out regions, joint
support and incremental performance over the additive model are required.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from kiri.fog_community import CONTROLS,matrix,site_loss,OTHER

BASE=["temperature","log_precipitation","elevation","lat","lon"]
MIN_QUADRANT=3
MIN_Q_REGIONS=2

def joint_support(tr,te):
    """Freeze discovery medians, require all four observed joint cells in
    each partition. No marginal-only extrapolation of interaction."""
    f=float(tr.fog.median());p=float(tr.log_precipitation.median())
    report={}
    for label,d in (("discovery",tr),("validation",te)):
        for rain in (False,True):
            for fog in (False,True):
                q=d[d.log_precipitation.gt(p).eq(rain)&d.fog.gt(f).eq(fog)]
                report[f"{label}_{int(rain)}{int(fog)}"]=dict(sites=len(q),regions=int(q.region.nunique()))
    ok=all(v["sites"]>=MIN_QUADRANT and v["regions"]>=MIN_Q_REGIONS for v in report.values())
    return ok,report,f,p

def features(sc,s,kind):
    z=sc.transform(s[BASE+["fog"]]);x=z[:,:-1]
    a=np.column_stack([x,x*x])
    if kind=="baseline":return a
    a=np.column_stack([a,z[:,-1]])
    if kind=="interaction":a=np.column_stack([a,z[:,-1]*z[:,1]])
    return a

def support_residual(sc,s,kind):
    a=features(sc,s,kind)
    x=np.column_stack([np.ones(len(a)),a[:,:-1]])
    z=a[:,-1]
    # Standardize the residual by the interaction column's own scale.
    sd=np.std(z)
    return float(np.std(z-x@np.linalg.lstsq(x,z,rcond=None)[0])/sd) if sd>1e-12 else 0.

def fit(s,g,classes,kind):
    sc=StandardScaler().fit(s[BASE+["fog"]])
    x=features(sc,s,kind);y=matrix(g,s,classes)
    if (y.sum(axis=0)<=0).any() or (y.sum(axis=1)<=0).any():raise ValueError("empty class or station")
    i,j=np.nonzero(y);w=y[i,j]/y.sum(axis=1)[i]
    m=LogisticRegression(C=10.,max_iter=2000,tol=1e-6).fit(x[i],j,sample_weight=w)
    if m.n_iter_.max()>=2000:raise ValueError("nonconvergence")
    if not np.array_equal(m.classes_,np.arange(y.shape[1])):raise ValueError("class mismatch")
    def pred(q):return m.predict_proba(features(sc,q,kind))
    return sc,m,pred

def compare(s,y,p0,p1):
    d=site_loss(y,p0)-site_loss(y,p1)
    r=s.assign(delta=d).groupby("region").delta.mean()
    return dict(mean=float(r.mean()),median=float(r.median()),improved=int((r>0).sum()),
        regions=len(r),positive=bool(r.mean()>0 and r.median()>0 and (r>0).sum()>len(r)/2))

def contrast_bounds(tr,te,fmed,pmed):
    # At observed rain quartiles in both partitions; common fog interval
    # across wet/dry halves AND both spatial splits. No extrapolation.
    low=float(tr.log_precipitation.quantile(.25));high=float(tr.log_precipitation.quantile(.75))
    if not low<pmed<high:return None
    subsets=[d[d.log_precipitation.gt(pmed).eq(wet)] for d in (tr,te) for wet in (False,True)]
    if any(len(v)==0 for v in subsets):return None
    for i,v in enumerate(subsets):
        p=high if i%2 else low
        if not v.log_precipitation.min()<=p<=v.log_precipitation.max():return None
    fl=max(float(v.fog.min()) for v in subsets)
    fh=min(float(v.fog.max()) for v in subsets)
    if fh-fl<.002:return None
    # Common marginal ranges within the two rainfall strata are necessary,
    # not full multivariate overlap. Never present as physiological effect.
    return low,high,fl,fh

def relative_coefficients(obj,low,high,fl,fh):
    sc,m,_=obj;zlo=(low-sc.mean_[1])/sc.scale_[1];zhi=(high-sc.mean_[1])/sc.scale_[1]
    df=(fh-fl)/sc.scale_[-1]
    coef=m.coef_[:-1]-m.coef_[-1]
    return df*(coef[:,-2]+zlo*coef[:,-1]),df*(coef[:,-2]+zhi*coef[:,-1])

def panel(g,s):
    r=dict(status="blocked",reason="",input_sites=int(g.station.nunique()))
    d=s[s.station.isin(g.station)].copy()
    d=d[np.isfinite(d[BASE+["fog"]]).all(axis=1)]
    tr=d[d.split.eq("discovery")];te=d[d.split.eq("validation")]
    r.update(train_sites=len(tr),test_sites_before_overlap=len(te))
    if min(len(tr),len(te))<12:return dict(r,reason="insufficient_station_support"),[]
    cols=BASE+["fog"]
    te=te[((te[cols]>=tr[cols].min())&(te[cols]<=tr[cols].max())).all(axis=1)]
    r.update(test_sites=len(te),overlap=len(te)/r["test_sites_before_overlap"],
        train_regions=int(tr.region.nunique()),test_regions=int(te.region.nunique()))
    if r["overlap"]<.7:return dict(r,reason="insufficient_environmental_overlap"),[]
    if min(len(tr),len(te))<12 or min(tr.region.nunique(),te.region.nunique())<4:
        return dict(r,reason="insufficient_spatial_support"),[]
    if min(tr.fog.gt(0).sum(),te.fog.gt(0).sum())<5:return dict(r,reason="insufficient_nonzero_fog"),[]
    ok,q,fmed,pmed=joint_support(tr,te);r["joint_support"]=q
    if not ok:return dict(r,reason="insufficient_joint_rain_fog_support"),[]
    for kind in ("additive","interaction"):
        ss=[support_residual(StandardScaler().fit(v[cols]),v,kind) for v in (tr,te)]
        r[kind+"_residual_train"],r[kind+"_residual_test"]=ss
        if min(ss)<.2:return dict(r,reason=kind+"_not_separable"),[]
    a=g[g.station.isin(tr.station)];b=g[g.station.isin(te.station)]
    f=a.groupby("sp").agg(n=("n","sum"),sites=("station","nunique"))
    classes=sorted(f.index[(f.n>=15)&(f.sites>=5)])
    r["modeled_species"]=len(classes)
    if len(classes)<3 or OTHER in classes or a.loc[~a.sp.isin(classes),"n"].sum()<=0:
        return dict(r,reason="insufficient_training_species"),[]
    y=matrix(b,te,classes)
    try:
        m0=fit(tr,a,classes,"baseline");m1=fit(tr,a,classes,"additive");m2=fit(tr,a,classes,"interaction")
    except ValueError as e:
        if str(e)!="nonconvergence":raise
        return dict(r,reason=str(e)),[]
    r.update(status="tested",reason="",
        additive=compare(te,y,m0[2](te),m1[2](te)),
        interaction=compare(te,y,m1[2](te),m2[2](te)),
        total=compare(te,y,m0[2](te),m2[2](te)))
    bounds=contrast_bounds(tr,te,fmed,pmed)
    if bounds is None:return dict(r,contrast_status="insufficient_common_contrast_range"),[]
    r["contrast_bounds"]=dict(rain_low_mm=float(np.expm1(bounds[0])),rain_high_mm=float(np.expm1(bounds[1])),fog_low=bounds[2],fog_high=bounds[3])
    if y.sum(axis=0).min()<=0:return dict(r,contrast_status="validation_class_missing"),[]
    try:m3=fit(te,b,classes,"interaction")
    except ValueError as e:
        if str(e)!="nonconvergence":raise
        return dict(r,contrast_status=str(e)),[]
    l0,h0=relative_coefficients(m2,*bounds);l1,h1=relative_coefficients(m3,*bounds)
    freq=b.groupby("sp").station.nunique()
    rows=[]
    for i,sp in enumerate(classes):
        n=int(freq.get(sp,0))
        # Log ratio of species to the fixed pooled OTHER class; not absolute
        # occurrence. Difference-in-differences tests compensation-shaped response.
        a0=float(l0[i]-h0[i]);a1=float(l1[i]-h1[i])
        sign=bool(n>=5 and min(l0[i],l1[i])>=.1 and min(a0,a1)>=.1)
        rows.append(dict(sp=sp,train_sites=int(f.loc[sp,"sites"]),test_sites=n,
            low_rain_log_ratio_discovery=float(l0[i]),high_rain_log_ratio_discovery=float(h0[i]),
            low_rain_log_ratio_validation=float(l1[i]),high_rain_log_ratio_validation=float(h1[i]),
            dry_minus_wet_discovery=a0,dry_minus_wet_validation=a1,
            compensation_shaped_relative_signal=bool(sign and r["interaction"]["positive"] and r["total"]["positive"])))
    return dict(r,contrast_status="tested_relative_to_other"),rows
