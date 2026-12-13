"""Native-column weighted community prediction on sampled model-liquid proxy.
Different estimand from confirmed species SDM; no fine-scale fog truth.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from kiri.fog_community import matrix,site_loss,OTHER

CONTROLS=["temperature","precipitation","elevation","total_cloud","lat","lon"]

def prep(cells):
    d=cells[cells.coverage.ge(.8)&np.isfinite(cells[CONTROLS+["fog"]]).all(axis=1)].copy()
    if d.cell_id.duplicated().any() or not d.fog.between(0,1).all():
        raise ValueError("invalid cells")
    if d.groupby("native_id").split.nunique().max()>1 or d.groupby("native_id").region.nunique().max()>1:
        raise ValueError("native-column split leakage")
    d["fog_between"]=d.groupby("native_id").fog.transform("mean")
    d["fog_within"]=d.fog-d.fog_between
    d["station"]=d.cell_id
    return d

def weights(s):
    return 1/s.groupby("native_id").native_id.transform("size").to_numpy(float)

def design(z):
    n=len(CONTROLS)
    return np.column_stack([z[:,:n],z[:,:n]**2,z[:,n:]])

def residual(s,var,extra=()):
    z=StandardScaler().fit_transform(s[CONTROLS+list(extra)+[var]])
    x=np.column_stack([np.ones(len(z)),design(z[:,:-1])])
    w=np.sqrt(weights(s))
    e=z[:,-1]-x@np.linalg.lstsq(x*w[:,None],z[:,-1]*w,rcond=None)[0]
    return float(np.sqrt(np.average(e**2,weights=w*w)))

def fit(s,counts,classes,extra=()):
    cols=CONTROLS+list(extra)
    scale=StandardScaler().fit(s[cols],sample_weight=weights(s))
    x=design(scale.transform(s[cols]));y=matrix(counts,s,classes)
    if (y.sum(axis=0)<=0).any() or (y.sum(axis=1)<=0).any():raise ValueError("empty class or cell")
    i,j=np.nonzero(y);w=y[i,j]/y.sum(axis=1)[i]*weights(s)[i]
    m=LogisticRegression(C=10.,max_iter=2000,tol=1e-6).fit(x[i],j,sample_weight=w)
    if m.n_iter_.max()>=2000:raise ValueError("fit_nonconvergence")
    if not np.array_equal(m.classes_,np.arange(y.shape[1])):raise ValueError("class mismatch")
    return lambda q:m.predict_proba(design(scale.transform(q[cols])))

def compare(s,y,p0,p1):
    d=site_loss(y,p0)-site_loss(y,p1)
    a=s.assign(delta=d).groupby(["region","native_id"]).delta.mean().groupby("region").mean()
    return dict(mean=float(a.mean()),median=float(a.median()),improved=int((a>0).sum()),
        regions=len(a),positive=bool(a.mean()>0 and a.median()>0 and (a>0).sum()>len(a)/2))

def enough(s):
    return len(s)>=30 and s.native_id.nunique()>=12 and s.region.nunique()>=4

def panel(g,cells):
    r=dict(status="blocked",input_cells=int(g.station.nunique()))
    s=cells[cells.station.isin(g.station)]
    tr=s[s.split.eq("discovery")];te=s[s.split.eq("validation")]
    r.update(train_cells=len(tr),test_cells_before_overlap=len(te))
    if not enough(tr) or not enough(te):return dict(r,reason="insufficient_native_or_region_support")
    cols=CONTROLS+["fog","fog_between","fog_within"]
    te=te[((te[cols]>=tr[cols].min())&(te[cols]<=tr[cols].max())).all(axis=1)]
    r.update(test_cells=len(te),overlap=len(te)/r["test_cells_before_overlap"],
        train_native=tr.native_id.nunique(),test_native=te.native_id.nunique(),
        train_regions=tr.region.nunique(),test_regions=te.region.nunique())
    if r["overlap"]<.7:return dict(r,reason="insufficient_environmental_overlap")
    if not enough(te):return dict(r,reason="insufficient_support_after_overlap")
    if min(tr.loc[tr.fog.gt(0),"native_id"].nunique(),te.loc[te.fog.gt(0),"native_id"].nunique())<5:
        return dict(r,reason="insufficient_nonzero_proxy_columns")
    a=g[g.station.isin(tr.station)].merge(tr[["station","native_id"]],on="station",validate="many_to_one")
    b=g[g.station.isin(te.station)]
    f=a.groupby("sp").agg(n=("n","sum"),native=("native_id","nunique"))
    classes=sorted(f.index[(f.n>=15)&(f.native>=5)])
    r["modeled_species"]=len(classes)
    if len(classes)<3 or OTHER in classes or a.loc[~a.sp.isin(classes),"n"].sum()<=0:
        return dict(r,reason="insufficient_training_species")
    if min(residual(tr,"fog"),residual(te,"fog"))<.2:
        return dict(r,reason="fog_not_separable_from_baseline")
    y=matrix(b,te,classes)
    try:
        m0=fit(tr,a,classes);m1=fit(tr,a,classes,("fog",))
        r.update(status="tested",reason="")
        def add(label,p0,p1):
            r[label+"_status"]="tested"
            for k,v in compare(te,y,p0,p1).items():r[label+"_"+k]=v
        add("total",m0(te),m1(te))
        if min(residual(tr,"fog_between"),residual(te,"fog_between"))<.2:
            return dict(r,between_status="blocked_residual")
        m2=fit(tr,a,classes,("fog_between",))
        add("between",m0(te),m2(te))
        if min(residual(tr,"fog_within",("fog_between",)),residual(te,"fog_within",("fog_between",)))<.2:
            return dict(r,within_status="blocked_residual")
        m3=fit(tr,a,classes,("fog_between","fog_within"))
        add("within",m2(te),m3(te))
    except ValueError as e:
        if str(e)!="fit_nonconvergence":raise
        if r["status"]=="tested":r["decomposition_error"]=str(e)
        else:r["reason"]=str(e)
    return r

def run_panels(counts,cells):
    if counts.duplicated(["panel_id","station","sp"]).any() or not counts.station.isin(cells.station).all():
        raise ValueError("invalid join")
    n=counts.n.to_numpy(float)
    if not np.isfinite(n).all() or (n<=0).any() or (n!=np.floor(n)).any():raise ValueError("invalid counts")
    return pd.DataFrame([dict(panel_id=k,**panel(g,cells)) for k,g in counts.groupby("panel_id",sort=True)])
