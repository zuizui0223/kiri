"""Frozen candidate focal-vs-rest record share on new dates/source panels.
Binary relative share is a sensitivity to the original multinomial share.
It is not abundance, occupancy, or a species-level confirmation.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.special import xlogy
from kiri.fog_community import CONTROLS,residual_sd

def support(s,exposures):
    tr=s[s.split.eq("discovery")].copy()
    te=s[s.split.eq("validation")].copy()
    r=dict(train_sites=len(tr),test_sites_before_overlap=len(te))
    if min(len(tr),len(te))<12:return tr,te,dict(r,reason="insufficient_station_support")
    cols=CONTROLS+list(exposures)
    te=te[((te[cols]>=tr[cols].min())&(te[cols]<=tr[cols].max())).all(axis=1)].copy()
    r.update(test_sites=len(te),overlap=len(te)/r["test_sites_before_overlap"],
        train_regions=tr.region.nunique(),test_regions=te.region.nunique())
    if r["overlap"]<.7:return tr,te,dict(r,reason="insufficient_environmental_overlap")
    if min(len(tr),len(te))<12 or min(tr.region.nunique(),te.region.nunique())<4:
        return tr,te,dict(r,reason="insufficient_spatial_regions")
    for k in exposures:
        if min(tr[k].gt(0).sum(),te[k].gt(0).sum())<5:
            return tr,te,dict(r,reason="insufficient_nonzero_fog_sites")
        a,b=(residual_sd(q.assign(fog=q[k])) for q in (tr,te))
        r[k+"_residual_discovery"]=a;r[k+"_residual_validation"]=b
        if min(a,b)<.2:return tr,te,dict(r,reason="fog_not_separable")
    return tr,te,dict(r,reason="")

def fit(s,focal,other,exposure=None):
    fs=CONTROLS+([exposure] if exposure else [])
    sc=StandardScaler().fit(s[fs])
    def des(q):
        z=sc.transform(q[fs]);k=len(CONTROLS)
        return np.column_stack([z[:,:k],z[:,:k]**2,z[:,k:]])
    x=des(s);f=np.asarray(focal,float);o=np.asarray(other,float)
    if np.any(f+o<=0) or f.sum()<=0 or o.sum()<=0:raise ValueError("empty count")
    p=f/(f+o);w=np.r_[p,1-p];y=np.r_[np.ones(len(p)),np.zeros(len(p))]
    m=LogisticRegression(C=10.,max_iter=2000,tol=1e-6).fit(np.vstack([x,x]),y,sample_weight=w)
    if m.n_iter_.max()>=2000:raise ValueError("nonconvergence")
    return lambda q:np.clip(m.predict_proba(des(q))[:,1],1e-12,1-1e-12)

def loss(f,o,p):
    y=np.asarray(f)/(np.asarray(f)+np.asarray(o))
    return -xlogy(y,p)-xlogy(1-y,1-p)

def contrast(pred,s,k,lo,hi):
    return float(np.log(pred(s.assign(**{k:hi}))/pred(s.assign(**{k:lo}))).mean())

def evaluate(counts,sites,candidates,exposures):
    """One source x radius x taxon group; candidates frozen outside data.
    No raw coordinates or observer identifiers returned.
    """
    if sites.station.duplicated().any() or counts.duplicated(["station","sp"]).any():
        raise ValueError("duplicate keys")
    n=counts.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():raise ValueError("invalid counts")
    s=sites[sites.station.isin(counts.station)].copy()
    s=s[np.isfinite(s[CONTROLS+list(exposures)]).all(axis=1)]
    tr,te,g=support(s,exposures)
    out=[]
    totals=counts.groupby("station").n.sum()
    for c in candidates.itertuples(index=False):
        r=dict(sp=str(c.sp),species_name=c.species_name,original_direction=int(c.original_direction),
            status="blocked",**g)
        if g["reason"]:
            out.append(r);continue
        f=counts[counts.sp.eq(c.sp)].set_index("station").n
        train_f=tr.station.map(f).fillna(0).to_numpy();test_f=te.station.map(f).fillna(0).to_numpy()
        train_o=tr.station.map(totals).to_numpy()-train_f
        test_o=te.station.map(totals).to_numpy()-test_f
        r.update(focal_train_sites=int((train_f>0).sum()),focal_test_sites=int((test_f>0).sum()),
            focal_train_counts=int(train_f.sum()),focal_test_counts=int(test_f.sum()))
        if min((train_f>0).sum(),(test_f>0).sum(),(train_o>0).sum(),(test_o>0).sum())<5 or train_f.sum()<15:
            out.append(dict(r,reason="insufficient_focal_species_support"));continue
        m0=fit(tr,train_f,train_o)
        base=loss(test_f,test_o,m0(te));valid=True
        for k in exposures:
            lo,hi=tr[k].quantile([.25,.75])
            if hi<=lo or lo<te[k].min() or hi>te[k].max():
                valid=False;r[k+"_status"]="contrast_outside_common_support";continue
            m1=fit(tr,train_f,train_o,k);m2=fit(te,test_f,test_o,k)
            a,b=contrast(m1,tr,k,lo,hi),contrast(m2,te,k,lo,hi)
            d=base-loss(test_f,test_o,m1(te))
            region=te.assign(delta=d).groupby("region").delta.mean()
            r[k+"_status"]="tested"
            r[k+"_discovery_log_share"]=a;r[k+"_validation_log_share"]=b
            r[k+"_delta_log_score"]=float(region.mean())
            r[k+"_regions_improved"]=int((region>0).sum())
            r[k+"_regions_tested"]=len(region)
            r[k+"_direction_agrees"]=bool(min(abs(a),abs(b))>=.1 and np.sign(a)==c.original_direction and np.sign(b)==c.original_direction)
            r[k+"_direction_and_prediction"]=bool(r[k+"_direction_agrees"] and region.mean()>0 and region.median()>0 and (region>0).sum()>len(region)/2)
        r["status"]="tested" if valid else "blocked"
        r["reason"]="" if valid else "contrast_outside_common_support"
        r["all_exposures_direction_and_prediction"]=bool(valid and all(r[k+"_direction_and_prediction"] for k in exposures))
        out.append(r)
    return pd.DataFrame(out)
