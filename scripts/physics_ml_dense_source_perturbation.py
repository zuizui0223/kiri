"""V0.29: paired source-region perturbation, conditional on frozen target cohorts.

Same 93 source sites and fixed two feature sets; refit only from 2019.
No target labels in fitting, no new data, hyperparameter or candidate search.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.physics_ml_disjoint_reference_2017 import read
from scripts.physics_ml_dense_reference_transfer import FS
from scripts.physics_ml_exposure_increment import ALPHA,enough,metrics
from scripts.physics_ml_exposure_bounds_audit import sensitivity

FEATURES=("offset_half_geometry_static","offset_half_full")
EXPECTED={2016:34,2017:54,2018:64}
MODES=("all_source","exclude_target_zone")
BOOT=300
def fit_pair(a,q,feature):
    """Only source rows/rates enter fit; q's target rates never accessed."""
    x=a[FS[feature]]
    t=q[FS[feature]]
    preds=[]
    if not enough(a) or a.sparse_rate.gt(0).sum()<5:raise ValueError("source support")
    for col in ("sparse_rate","ref_rate"):
        m=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
        m.fit(x,np.sqrt(a[col].to_numpy(float)))
        preds.append(np.clip(m.predict(t),0,1)**2)
    return np.column_stack(preds)

def predict_pair(a,q,feature,mode):
    z=np.full((len(q),2),np.nan)
    for zone in sorted(q.zone.unique()) if mode==MODES[1] else [None]:
        ix=q.zone.eq(zone).to_numpy() if mode==MODES[1] else np.ones(len(q),bool)
        tr=a[~a.zone.eq(zone)] if mode==MODES[1] else a
        z[ix]=fit_pair(tr,q.loc[ix],feature)
    if not np.isfinite(z).all():raise ValueError("incomplete predictions")
    return z

def score(q,p):
    y=q.ref_rate.to_numpy(float)
    e=(p[:,0]-y)**2-(p[:,1]-y)**2
    z=q.assign(delta=e).groupby("zone").delta.mean()
    u=q.assign(observed_fog=q.ref_fog,known_n=q.ref_known,n=q.ref_n,
               pred_sparse=p[:,0],pred_dense=p[:,1])
    lo=sensitivity(u,"pred_sparse","pred_dense",np.ones(len(u)))["bounds"]["1.0"]["lower"]
    return dict(gain=float(e.mean()),equal_zone_gain=float(z.mean()),
        missing_lower=float(lo),sparse_rmse=metrics(y,p[:,0])["rmse"],dense_rmse=metrics(y,p[:,1])["rmse"])

def summarize(rows):
    a=pd.DataFrame(rows)
    good=a[a.status.eq("ok")]
    r=dict(attempted=len(a),evaluated=len(good),blocked=len(a)-len(good))
    if len(good):
        for k in ("gain","equal_zone_gain","missing_lower"):
            v=good[k].to_numpy(float)
            r[k]=dict(min=float(v.min()),max=float(v.max()),median=float(np.median(v)),
                q025=float(np.quantile(v,.025)),q975=float(np.quantile(v,.975)),positive=int((v>0).sum()))
    return r

def run(frozen,influence,out):
    frozen,influence,out=map(pathlib.Path,(frozen,influence,out));out.mkdir(parents=True,exist_ok=True)
    s=json.loads((frozen/"summary.json").read_text())
    v=json.loads((influence/"summary.json").read_text())
    if not s["gate"] or (s["planned"],s["eligible"],s["zones"],s["positive"])!=(520,93,23,67):raise ValueError("source identity")
    if v["status"]!="retrospective_dense_reference_geographic_influence":raise ValueError("V0.28 identity")
    a=read(frozen/"source_reference.csv.gz")
    a=a[a.eligible&a.matched_n.ge(30)&a.sparse_rate.notna()].copy()
    if (len(a),a.zone.nunique())!=(93,23) or not np.allclose(a.ref_rate,a.observed_rate,atol=1e-12,rtol=0):raise ValueError("source cohort")
    target=read(influence/"fixed_predictions.csv.gz")
    if target.duplicated(["group","STATION"]).any():raise ValueError("target duplication")
    zones=sorted(a.zone.unique())
    # Cluster draws are fixed by seed and source geography only, shared across comparisons.
    rng=np.random.default_rng(629)
    draws=rng.integers(0,len(zones),(BOOT,len(zones)))
    parts={k:a[a.zone.eq(k)] for k in zones}
    bootstrap=[pd.concat([parts[zones[i]] for i in draw],ignore_index=True) for draw in draws]
    report=dict(status="retrospective_paired_source_region_perturbation",source_sites=len(a),
        source_zones=len(zones),source_high1500=int(a.ELEVATION.ge(1500).sum()),groups={},
        warning="Conditional on fixed target labels/sites; source-only perturbation, not independent prospective validation or a joint uncertainty CI. Cluster resamples duplicate source zones; unchanged alpha10/sqrt-rate ridge. All source deletion contrasts and draws retained, no model selection. No biological or physical fog-layer release.")
    rows=[]
    for year,n in EXPECTED.items():
        for mode in MODES:
            group=f"{year}:{mode}"+(":dense" if year==2017 else "")
            q=target[target.group.eq(group)].copy()
            if len(q)!=n or q.STATION.duplicated().any() or set(q.STATION)&set(a.STATION) or set(q.block)&set(a.block):
                raise ValueError("fixed target cohort")
            r={}
            for k in FEATURES:
                orig=q[["sparse_"+k,"dense_"+k]].to_numpy(float)
                # Exact replay of original paired fit, then perturb source only.
                p=predict_pair(a,q,k,mode)
                if not np.allclose(p,orig,atol=1e-10,rtol=0):raise ValueError("fixed prediction replay")
                rec=[]
                for zone in zones:
                    row=dict(group=group,feature=k,design="delete_source_zone",replicate=zone,status="ok")
                    try:row.update(score(q,predict_pair(a[~a.zone.eq(zone)],q,k,mode)))
                    except ValueError as e:row.update(status="blocked",reason=str(e))
                    rec.append(row)
                # All-source cluster bootstrap only; leave-target-zone-out remains
                # the distinct, more stringent source deletion test.
                if mode==MODES[0]:
                    for i,tr in enumerate(bootstrap):
                        row=dict(group=group,feature=k,design="source_zone_bootstrap",replicate=str(i),status="ok")
                        try:row.update(score(q,predict_pair(tr,q,k,mode)))
                        except ValueError as e:row.update(status="blocked",reason=str(e))
                        rec.append(row)
                t=pd.DataFrame(rec)
                r[k]=dict(original=score(q,orig),
                    perturbations={name:summarize(g.to_dict("records")) for name,g in t.groupby("design")})
                rows.extend(rec)
            report["groups"][group]=r
            print(json.dumps(dict(group=group,sites=len(q),models=r),allow_nan=False),flush=True)
    pd.DataFrame(rows).to_csv(out/"source_perturbations.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("frozen","influence","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
