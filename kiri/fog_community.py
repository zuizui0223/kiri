"""Station-centered multi-species record composition, NOT ecological occupancy.

The new estimand is community record-share prediction, not relaxation of the
V0.1/V0.3 per-species confirmation gates. Fit fixed regularized multinomial
models with equal total training weight per sampled station.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import xlogy

CONTROLS=["temperature","precipitation","elevation","lat","lon"]
MIN_SITES=12
MIN_REGIONS=4
MIN_FOG_POSITIVE=5
MIN_SPECIES_SITES=5
MIN_SPECIES_COUNTS=15
MIN_CLASSES=3
OTHER="__other__"

def station_split(sites):
    q=sites.copy()
    rx=np.floor(q.lon/2).astype(int);ry=np.floor(q.lat/2).astype(int)
    q["region"]=[f"{a}:{b}" for a,b in zip(rx,ry)]
    q["split"]=np.where((rx+ry)%2==0,"discovery","validation")
    x=q.lon-2*rx;y=q.lat-2*ry
    q["buffer_ok"]=(x>=.25)&(x<1.75)&(y>=.25)&(y<1.75)
    return q

def matrix(counts,sites,classes):
    d=counts[counts.station.isin(sites.station)].copy()
    d["label"]=d.sp.where(d.sp.isin(classes),OTHER)
    a=d.groupby(["station","label"]).n.sum().unstack(fill_value=0)
    return a.reindex(index=sites.station,columns=list(classes)+[OTHER],fill_value=0).to_numpy(float)

def design(scaler,sites,fog):
    z=scaler.transform(sites[CONTROLS+["fog"]])
    x=np.column_stack([z[:,:-1],z[:,:-1]**2])
    return np.column_stack([x,z[:,-1]]) if fog else x

def residual_sd(sites):
    z=StandardScaler().fit_transform(sites[CONTROLS+["fog"]])
    x=np.column_stack([np.ones(len(z)),z[:,:-1],z[:,:-1]**2])
    return float(np.std(z[:,-1]-x@np.linalg.lstsq(x,z[:,-1],rcond=None)[0]))

def fit(sites,counts,classes,include_fog):
    scaler=StandardScaler().fit(sites[CONTROLS+["fog"]])
    x=design(scaler,sites,include_fog)
    y=matrix(counts,sites,classes)
    if (y.sum(axis=1)<=0).any() or (y.sum(axis=0)<=0).any():
        raise ValueError("empty training class or site")
    i,j=np.nonzero(y)
    w=y[i,j]/y.sum(axis=1)[i]
    m=LogisticRegression(C=10.,solver="lbfgs",max_iter=2000,tol=1e-6)
    m.fit(x[i],j,sample_weight=w)
    if m.n_iter_.max()>=2000:raise ValueError("fit_nonconvergence")
    if not np.array_equal(m.classes_,np.arange(y.shape[1])):raise ValueError("class mismatch")
    def predict(q):
        return m.predict_proba(design(scaler,q,include_fog))
    return predict

def site_loss(y,p):
    if (y.sum(axis=1)<=0).any():raise ValueError("empty test station")
    q=y/y.sum(axis=1)[:,None]
    return -xlogy(q,np.clip(p,1e-12,1)).sum(axis=1)

def share_effect(pred,sites,lo,hi):
    a=sites.assign(fog=lo);b=sites.assign(fog=hi)
    p=np.clip(pred(a),1e-12,1);q=np.clip(pred(b),1e-12,1)
    return np.log(q/p).mean(axis=0)

def panel(counts,sites):
    """One fixed discovery/validation split; no validation-driven class selection."""
    r=dict(status="blocked",reason="",station_count=int(counts.station.nunique()))
    s=sites[sites.station.isin(counts.station)].copy()
    train=s[s.split.eq("discovery")].copy()
    test=s[s.split.eq("validation")].copy()
    r.update(train_sites=len(train),test_sites_before_overlap=len(test))
    if min(len(train),len(test))<MIN_SITES:
        return dict(r,reason="insufficient_station_support"),[]
    cols=CONTROLS+["fog"]
    lo,hi=train[cols].min(),train[cols].max()
    test=test[((test[cols]>=lo)&(test[cols]<=hi)).all(axis=1)].copy()
    r["test_overlap_fraction"]=len(test)/r["test_sites_before_overlap"]
    r.update(test_sites=len(test),train_regions=train.region.nunique(),test_regions=test.region.nunique())
    if r["test_overlap_fraction"]<.70:
        return dict(r,reason="insufficient_environmental_overlap"),[]
    if min(len(train),len(test))<MIN_SITES or min(train.region.nunique(),test.region.nunique())<MIN_REGIONS:
        return dict(r,reason="insufficient_spatial_regions"),[]
    if min(train.fog.gt(0).sum(),test.fog.gt(0).sum())<MIN_FOG_POSITIVE:
        return dict(r,reason="insufficient_observed_fog_sites"),[]
    sd0,sd1=residual_sd(train),residual_sd(test)
    r.update(residual_fog_sd_train=sd0,residual_fog_sd_test=sd1)
    if min(sd0,sd1)<.20:
        return dict(r,reason="fog_not_separable_from_baseline"),[]
    tr=counts[counts.station.isin(train.station)]
    te=counts[counts.station.isin(test.station)]
    freq=tr.groupby("sp").agg(n=("n","sum"),sites=("station","nunique"))
    classes=sorted(freq.index[(freq.n>=MIN_SPECIES_COUNTS)&(freq.sites>=MIN_SPECIES_SITES)])
    r["modeled_species"]=len(classes)
    if len(classes)<MIN_CLASSES or OTHER in classes:
        return dict(r,reason="insufficient_training_species"),[]
    # Other class must be represented in training.
    if tr[~tr.sp.isin(classes)].n.sum()<=0:
        return dict(r,reason="no_other_training_class"),[]
    try:
        m0=fit(train,tr,classes,False);m1=fit(train,tr,classes,True)
    except ValueError as e:
        if str(e)!="fit_nonconvergence":raise
        return dict(r,reason=str(e)),[]
    y=matrix(te,test,classes)
    d=site_loss(y,m0(test))-site_loss(y,m1(test))
    a=test.assign(delta=d).groupby("region").delta.mean()
    r.update(status="tested",mean_delta_log_score=float(a.mean()),
        median_delta_log_score=float(a.median()),regions_improved=int((a>0).sum()),
        validation_regions=len(a),site_weighted_delta_log_score=float(d.mean()))
    r["community_increment"]=bool(a.mean()>0 and a.median()>0 and (a>0).sum()>len(a)/2)
    # Species contrast is relative share (against all other classes), not occurrence.
    # Rank only as exploratory; validation refit uses original frozen classes.
    q25,q75=train.fog.quantile([.25,.75])
    if q75<=q25:return dict(r,species_contrast_status="no_fog_iqr"),[]
    if y.sum(axis=0).min()<=0:
        return dict(r,species_contrast_status="validation_class_missing"),[]
    try:m2=fit(test,te,classes,True)
    except ValueError as e:
        if str(e)!="fit_nonconvergence":raise
        return dict(r,species_contrast_status=str(e)),[]
    common_low=max(train.fog.min(),test.fog.min())
    common_high=min(train.fog.max(),test.fog.max())
    if q25<common_low or q75>common_high:
        return dict(r,species_contrast_status="fog_contrast_outside_common_support"),[]
    b0=share_effect(m1,train,float(q25),float(q75))
    b1=share_effect(m2,test,float(q25),float(q75))
    tf=te.groupby("sp").station.nunique()
    species=[]
    for i,sp in enumerate(classes):
        n=int(tf.get(sp,0))
        signal=bool(r["community_increment"] and n>=MIN_SPECIES_SITES and
            abs(b0[i])>=.10 and abs(b1[i])>=.10 and np.sign(b0[i])==np.sign(b1[i]))
        species.append(dict(sp=sp,train_sites=int(freq.loc[sp,"sites"]),test_sites=n,
            discovery_log_share_change=float(b0[i]),validation_log_share_change=float(b1[i]),
            concordant_exploratory_share_signal=signal))
    return dict(r,species_contrast_status="tested_relative_share"),species

def run_panels(counts,sites):
    if sites.station.duplicated().any():raise ValueError("duplicate station")
    if counts.duplicated(["panel_id","station","sp"]).any():raise ValueError("duplicate species station panel")
    if not counts.station.isin(sites.station).all():raise ValueError("unjoined station")
    n=counts.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():
        raise ValueError("invalid counts")
    if not np.isfinite(sites[CONTROLS+["fog"]]).all(axis=None):raise ValueError("invalid environment")
    if sites.groupby("region").split.nunique().max()>1:raise ValueError("split leakage")
    if not sites.fog.between(0,1).all():raise ValueError("observed rate outside bounds")
    rs=[];ss=[]
    for pid,g in counts.groupby("panel_id",sort=True):
        r,sp=panel(g,sites);rs.append(dict(panel_id=pid,**r))
        ss.extend(dict(panel_id=pid,**v) for v in sp)
    return pd.DataFrame(rs),pd.DataFrame(ss)
