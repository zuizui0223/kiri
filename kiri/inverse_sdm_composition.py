"""Record-composition sensitivity for presence-only data, not occupancy."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from kiri.inverse_sdm import (validate_cells, baseline, MIN_COVERAGE, MIN_CLASS_TRAIN,
    MIN_CLASS_BLOCK, MIN_BLOCKS, MIN_RESIDUAL_FOG_SD, MIN_ABS_BETA)

def eligible_blocks(d):
    n=d.assign(fc=d.focal.gt(0),oc=d.other.gt(0)).groupby("block")[["fc","oc"]].sum()
    return n.index[(n.fc>=MIN_CLASS_BLOCK)&(n.oc>=MIN_CLASS_BLOCK)]

def fit(d,controls):
    cols=list(controls)+["fog"]
    scale=StandardScaler().fit(d[cols])
    z=scale.transform(d[cols])
    x=baseline(z[:,:-1]);f=z[:,-1]
    b=pd.get_dummies(d.block,dtype=float).to_numpy()
    nuisance=np.column_stack([x,b])
    sd=float(np.std(f-nuisance@np.linalg.lstsq(nuisance,f,rcond=None)[0]))
    if sd<MIN_RESIDUAL_FOG_SD:raise ValueError("fog_not_separable_from_baseline_and_block")
    y=np.r_[np.ones(len(d)),np.zeros(len(d))]
    weight=np.r_[d.focal.to_numpy(),d.other.to_numpy()].astype(float)
    weight*=len(d)/weight.sum()
    models=[]
    for a in (nuisance,np.column_stack([x,f,b])):
        m=LogisticRegression(C=1.,max_iter=2000).fit(np.vstack([a,a]),y,sample_weight=weight)
        if m.n_iter_.max()>=2000:raise ValueError("fit_nonconvergence")
        models.append(m)
    k=x.shape[1];beta=float(models[1].coef_[0,k])
    def scores(t):
        zz=scale.transform(t[cols]);xx=baseline(zz[:,:-1])
        return xx@models[0].coef_[0,:k],xx@models[1].coef_[0,:k]+zz[:,-1]*beta
    return beta,sd,scores

def screen(d,controls,exposure_status):
    r=dict(panel_id=str(d.panel_id.iloc[0]),species_id=str(d.species_id.iloc[0]),
        exposure_status=exposure_status,mode="PO_composition",status="blocked",
        n_input=len(d),multiplicity_confirmed=False)
    if d.cell_id.duplicated().any():raise ValueError("duplicate panel cells")
    for c in ("focal","other"):
        v=d[c].to_numpy(float)
        if not np.isfinite(v).all() or (v<0).any() or (v!=np.floor(v)).any():
            raise ValueError("counts must be finite nonnegative integers")
    if ((d.focal+d.other)<=0).any():raise ValueError("empty recording cell")
    cols=list(controls)+["fog"]
    d=d[np.isfinite(d[cols+["coverage"]]).all(axis=1)&d.coverage.ge(MIN_COVERAGE)].copy()
    train=d[d.split.eq("discovery")];test=d[d.split.eq("validation")]
    r.update(n_discovery=len(train),n_validation_before_overlap=len(test))
    if min(train.focal.gt(0).sum(),train.other.gt(0).sum())<MIN_CLASS_TRAIN:
        return dict(r,reason="insufficient_discovery_class_cells")
    lo,hi=train[cols].min(),train[cols].max()
    test=test[((test[cols]>=lo)&(test[cols]<=hi)).all(axis=1)]
    r["validation_overlap_fraction"]=len(test)/max(1,r["n_validation_before_overlap"])
    if r["validation_overlap_fraction"]<.7:return dict(r,reason="insufficient_environmental_overlap")
    train=train[train.block.isin(eligible_blocks(train))]
    test=test[test.block.isin(eligible_blocks(test))]
    r.update(n_discovery_blocks=train.block.nunique(),n_validation_blocks=test.block.nunique())
    if min(r["n_discovery_blocks"],r["n_validation_blocks"])<MIN_BLOCKS:
        return dict(r,reason="insufficient_mixed_class_spatial_blocks")
    if any(min(g.focal.gt(0).sum(),g.other.gt(0).sum())<MIN_CLASS_TRAIN for g in (train,test)):
        return dict(r,reason="insufficient_class_cells_after_block_filter")
    try:
        b0,sd0,pred=fit(train,controls);b1,sd1,_=fit(test,controls)
    except ValueError as e:
        if str(e) in {"fog_not_separable_from_baseline_and_block","fit_nonconvergence"}:
            return dict(r,reason=str(e))
        raise
    s0,s1=pred(test);t=test.assign(s0=s0,s1=s1)
    a0=[];a1=[]
    for _,g in t.groupby("block"):
        y=np.r_[np.ones(len(g)),np.zeros(len(g))]
        w=np.r_[g.focal,g.other]
        a0.append(roc_auc_score(y,np.r_[g.s0,g.s0],sample_weight=w))
        a1.append(roc_auc_score(y,np.r_[g.s1,g.s1],sample_weight=w))
    delta=np.asarray(a1)-np.asarray(a0)
    direction="positive" if min(b0,b1)>=MIN_ABS_BETA else (
        "negative" if max(b0,b1)<=-MIN_ABS_BETA else "unresolved")
    return dict(r,status="tested",reason="",beta_discovery=b0,beta_validation_refit=b1,
        residual_fog_sd_discovery=sd0,residual_fog_sd_validation=sd1,
        mean_delta_record_auc=float(delta.mean()),median_delta_record_auc=float(np.median(delta)),
        blocks_improved=int((delta>1e-12).sum()),blocks_tested=len(delta),direction=direction,
        replicated_composition_signal=bool(direction!="unresolved" and
          (delta>1e-12).sum()>len(delta)/2 and np.median(delta)>0 and delta.mean()>0))

def screen_counts(counts,cells,controls,exposure_status):
    validate_cells(cells,controls)
    if cells.cell_id.duplicated().any():raise ValueError("duplicate environment cells")
    keys=["panel_id","species_id","cell_id"]
    if not set(keys+["record_count"]).issubset(counts) or counts[keys].isna().any().any():
        raise ValueError("missing count metadata")
    if counts.duplicated(keys).any():raise ValueError("preaggregate unique species-panel cells")
    v=counts.record_count.to_numpy(float)
    if not np.isfinite(v).all() or (v<=0).any() or (v!=np.floor(v)).any():
        raise ValueError("invalid positive integer record_count")
    if not counts.cell_id.isin(cells.cell_id).all():raise ValueError("unjoined occurrence cells")
    result=[]
    for pid,g in counts.groupby("panel_id",sort=True):
        total=g.groupby("cell_id").record_count.sum()
        pool=cells[cells.cell_id.isin(total.index)].copy()
        disc=pool.loc[pool.split.eq("discovery"),"cell_id"]
        eligible=g[g.cell_id.isin(disc)].groupby("species_id").cell_id.nunique()
        for sp in eligible.index[eligible>=MIN_CLASS_TRAIN]:
            focal=g[g.species_id.eq(sp)].set_index("cell_id").record_count
            d=pool.assign(panel_id=pid,species_id=sp,
                focal=pool.cell_id.map(focal).fillna(0),total=pool.cell_id.map(total))
            d["other"]=d.total-d.focal
            result.append(screen(d,controls,exposure_status))
    if not result:return pd.DataFrame(columns=["panel_id","species_id","mode","status","multiplicity_confirmed"])
    return pd.DataFrame(result)
