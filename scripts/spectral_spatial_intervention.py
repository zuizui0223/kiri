"""V0.31: same frozen model, remove or reverse within-pair spectral differences.
Counterfactual inputs are diagnostic interventions on features, NOT physical clouds
or causal estimates. The selected challenge only estimates pair discrimination.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from scripts.satellite_subgrid_audit import pair_rows,variants,group_counts,bootstrap_means

THERMAL=["bt13_K","bt13_minus07_K","bt13_minus15_K"]
REFLECTANCE=["r02","r04","r05","r06","r02_minus05","r02_minus06"]
KEYS=["slot","cell_lat","cell_lon"]

def pair_matrices(d,p):
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate prediction rows")
    src=d.set_index(["STATION","slot"],drop=False)
    def get(col):
        ix=pd.MultiIndex.from_arrays([p[col],p.slot],names=["STATION","slot"])
        return src.loc[ix].reset_index(drop=True).copy()
    return get("pos_station"),get("neg_station")

def intervene(a,b,features,mode):
    if len(a)!=len(b) or not features or len(features)!=len(set(features)):raise ValueError("invalid feature intervention")
    x,y=a.copy(),b.copy()
    aa=a[features].to_numpy(float);bb=b[features].to_numpy(float)
    if not np.isfinite(aa).all() or not np.isfinite(bb).all():raise ValueError("missing spectral input")
    if mode=="shared":
        x[features]=(aa+bb)/2;y[features]=(aa+bb)/2
    elif mode=="swap":
        x[features]=bb;y[features]=aa
    else:raise ValueError("unknown intervention")
    return x,y

def predict(obj,d):
    f=obj["features"]
    model=obj["model"];cal=obj["calibrator"]
    raw=logit(np.clip(model.predict_proba(d[f])[:,1],1e-6,1-1e-6)).reshape(-1,1)
    return cal.predict_proba(raw)[:,1]

def rank(a,b):
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("nonfinite scores")
    return np.where(a>b,1.,np.where(a==b,.5,0.))

def score_pairs(d,p,models,regime):
    if not len(p):return p.copy()
    a,b=pair_matrices(d,p)
    out=p.copy()
    # Check actual archived predictions reproduce before interpreting interventions.
    for name,obj in models.items():
        pa,pb=predict(obj,a),predict(obj,b)
        saved="p_"+name
        if not np.allclose(pa,a[saved],rtol=0,atol=1e-10) or not np.allclose(pb,b[saved],rtol=0,atol=1e-10):raise ValueError("frozen model replay mismatch "+name)
        out[name+"__observed"]=rank(pa,pb)
        if name not in ("era5_thermal","era5_thermal_reflectance"):continue
        spectral=[f for f in THERMAL+REFLECTANCE if f in obj["features"]]
        if set(THERMAL)-set(spectral):raise ValueError("missing thermal features")
        same=p.pixel_relation.eq("same").to_numpy()
        if same.any() and not np.allclose(a.loc[same,spectral],b.loc[same,spectral],rtol=0,atol=1e-6):
            raise ValueError("same actual scan pixel has inconsistent spectral inputs")
        groups={"all_spectral":spectral}
        if regime=="day" and name=="era5_thermal_reflectance":
            if not set(REFLECTANCE)<=set(spectral):raise ValueError("missing reflectance inputs")
            groups["reflectance_only"]=REFLECTANCE
            groups["thermal_only"]=THERMAL
        for group,features in groups.items():
            for mode in ("shared","swap"):
                x,y=intervene(a,b,features,mode)
                out[name+"__"+group+"__"+mode]=rank(predict(obj,x),predict(obj,y))
    return out

def summarize(p,models,regime):
    report=group_counts(p)
    report["passes_support_gate"]=report["mixed_column_times"]>=30 and report["days"]>=10 and report["positive_stations"]>=10
    if not len(p):return report
    cols=[c for c in p if "__" in c]
    g=p.groupby(KEYS)[cols].mean().reset_index()
    g["day"]=g.slot.dt.strftime("%Y-%m-%d")
    g["cell_block"]=[f"{int(np.floor(((x+180)%360-180)/2))}:{int(np.floor(y/2))}" for y,x in zip(g.cell_lat,g.cell_lon)]
    report["mean_cell_concordance"]={c:float(g[c].mean()) for c in cols}
    report["contrasts"]={}
    def delta(label,left,right):
        g["delta"]=g[left]-g[right]
        report["contrasts"][label]=dict(mean=float(g.delta.mean()),
            day_cluster=bootstrap_means(g,"delta","day"),block_cluster=bootstrap_means(g,"delta","cell_block"))
    for name in models:
        if name not in ("era5_thermal","era5_thermal_reflectance"):continue
        obs=name+"__observed"
        delta(name+"__total_increment",obs,"era5__observed")
        shared=name+"__all_spectral__shared"
        delta(name+"__local_feature_component",obs,shared)
        delta(name+"__shared_feature_component",shared,"era5__observed")
        delta(name+"__observed_minus_swapped",obs,name+"__all_spectral__swap")
        if regime=="day" and name=="era5_thermal_reflectance":
            for typ in ("reflectance_only","thermal_only"):
                delta(name+"__"+typ+"__local_component",obs,name+"__"+typ+"__shared")
    return report

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=json.loads((root/"metrics.json").read_text())
    pred=root/"challenge_predictions_for_ranking_only.csv.gz";model=root/"frozen_2024_models.joblib"
    report=dict(status="posthoc_frozen_model_spectral_spatial_intervention",parent_status=parent["status"],regimes={})
    if not pred.exists() and not model.exists():
        report["status"]="blocked_parent_no_supported_predictions"
    else:
        if not pred.exists() or not model.exists():raise ValueError("incomplete frozen parent")
        d=pd.read_csv(pred,dtype={"STATION":str});d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
        if not d.slot.dt.year.eq(2021).all() or not d.split.eq("test").all():raise ValueError("wrong challenge year or role")
        bundle=joblib.load(model)
        models=bundle["models"]
        for regime,q in d.groupby("challenge_regime"):
            if parent["regimes"][regime]["status"]!="independent_paired_ranking_evaluation":raise ValueError("unsupported parent regime")
            names=models[regime]
            p=pair_rows(q,actual=True)
            all_scores=score_pairs(q,p,names,regime)
            if len(all_scores):
                all_scores.to_csv(out/f"{regime}_counterfactual_pairs.csv.gz",index=False)
            subsets=variants(all_scores,actual=True)
            report["regimes"][regime]={k:summarize(v,names,regime) for k,v in subsets.items()}
    report["warning"]="Frozen model feature interventions; averaging or swapping spectra may be off-manifold. Observed minus shared is a model-specific diagnostic of local spectral contrast, not a causal effect or observed cloud property. Shared component includes model/feature-set differences. Thermal and reflectance components need not add because of interactions. Day/block intervals separate. Challenge selected on outcomes; no marginal probability calibration, prevalence or fine-resolution map validation."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
