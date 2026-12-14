"""ML-v0.4: context-dependent probability mixture of physics and ML.

Learn weights solely from date-cross-fitted 2024 calibration predictions.
The 2020/2023/2019 archive evaluations are previously inspected and retrospective.
No new fit of base learners, no external labels in weight estimation.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from sklearn.base import clone
from scripts.physics_ml_residual import (
    prepare,supported,prior_margin,raw_xgb,apply_cal,auc_delta)
from scripts.weather_only_transfer import load,raw
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.physics_ml_temporal_anchor import score

LEARNERS=("hgb","xgb","xgb_offset")
PHYS="physics_calibrated"
FOLDS=3
SHRINK_ROWS=1000

def context(d):
    e=pd.to_numeric(d.ELEVATION,errors="coerce")
    if not np.isfinite(e).all():raise ValueError("missing station elevation")
    band=np.select([e.ge(1500),e.ge(500)],["high","mid"],default="low")
    direct=np.where(d.era5_lwc_at_2m.notna(),"direct","unbracketed")
    return pd.Series(np.char.add(np.char.add(band.astype(str),":"),direct),index=d.index)

def small_gate(d,n=10):
    c=counts(d)
    return min(c["fog"],c["nonfog"])>=n and c["positive_sites"]>=3 and c["positive_days"]>=3

def margins(bundle,d):
    h=bundle["hgb"]
    return {PHYS:prior_margin(d,bundle["prior"]),
            "hgb":raw(h["model"],d,h["features"]).ravel(),
            "xgb":raw_xgb(bundle["xgb"],d),
            "xgb_offset":raw_xgb(bundle["offset"],d,bundle["prior"])}

def crossfit_calibration(bundle,ca):
    if not ca.slot.dt.year.eq(2024).all() or not ca.split.eq("cal").all():
        raise ValueError("only 2024 calibration role allowed")
    d=ca.reset_index(drop=True).copy()
    dates=sorted(d.day.unique())
    if len(dates)<FOLDS:return None,{"status":"blocked_too_few_dates"}
    fold=d.day.map({x:i%FOLDS for i,x in enumerate(dates)}).to_numpy()
    raw_scores=margins(bundle,d)
    cal={PHYS:bundle["cals"][PHYS],"hgb":bundle["hgb"]["calibrator"],
        "xgb":bundle["cals"]["xgb"],"xgb_offset":bundle["cals"]["xgb_offset"]}
    pred={k:np.full(len(d),np.nan) for k in raw_scores}
    report={"status":"crossfit","folds":{}}
    for i in range(FOLDS):
        tr=fold!=i;te=~tr
        report["folds"][str(i)]={"cal_fit":counts(d[tr]),"cal_holdout":counts(d[te])}
        if not small_gate(d[tr]) or not te.any():
            report["status"]="blocked_fold_support";return None,report
        for k,z in raw_scores.items():
            c=clone(cal[k]).fit(z[tr].reshape(-1,1),d.loc[tr,"fog"])
            pred[k][te]=apply_cal(c,z[te])
    if any(not np.isfinite(v).all() for v in pred.values()):raise RuntimeError("OOF missing")
    for k,v in pred.items():d["p_"+k]=v
    d["context"]=context(d)
    return d,report

def weight(y,p,q,prior=0.5,penalty=0.):
    """Brier-minimal convex ML weight with optional quadratic shrinkage."""
    y,p,q=[np.asarray(v,float) for v in (y,p,q)]
    if y.shape!=p.shape or y.shape!=q.shape or not len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("invalid mixture fit")
    if not (np.isfinite(p).all() and np.isfinite(q).all() and
            np.all((p>=0)&(p<=1)&(q>=0)&(q<=1)) and 0<=prior<=1 and penalty>=0):
        raise ValueError("invalid probabilities or shrinkage")
    delta=q-p
    den=np.dot(delta,delta)+penalty
    return float(np.clip((np.dot(delta,y-p)+penalty*prior)/den,0,1)) if den>0 else float(prior)

def fit_gate(oof,learner):
    if not oof.slot.dt.year.eq(2024).all() or not oof.split.eq("cal").all():
        raise ValueError("gate cannot fit external outcomes")
    p=oof["p_"+PHYS];q=oof["p_"+learner]
    w=weight(oof.fog,p,q)
    # Fixed pseudo-row penalty, scaled by the mean squared model contrast
    # in all 2024 OOF rows. Sparse strata fall back to the common weight.
    penalty=float(SHRINK_ROWS*np.mean((q-p)**2))
    g={}
    for key,z in oof.groupby("context",sort=True):
        active=small_gate(z,n=5)
        g[key]=dict(weight=weight(z.fog,z["p_"+PHYS],z["p_"+learner],w,penalty)
                    if active else w,passes_support=active,counts=counts(z))
    return dict(global_weight=w,penalty=penalty,groups=g)

def add_mixture(d,learner,gate):
    d=d.copy()
    p=d["p_"+PHYS];q=d["p_"+learner]
    if not p.between(0,1).all() or not q.between(0,1).all():raise ValueError("invalid inputs")
    w=gate["global_weight"]
    v=context(d).map({k:r["weight"] for k,r in gate["groups"].items()}).fillna(w)
    d["p_half_"+learner]=.5*p+.5*q
    d["p_global_"+learner]=(1-w)*p+w*q
    d["p_context_"+learner]=(1-v)*p+v*q
    d["w_context_"+learner]=v
    return d

def read_predictions(path,archive):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    keys=["panel","regime","scope","STATION","slot"]
    if d.duplicated(keys).any() or not d.fog.isin([0,1]).all():raise ValueError("bad frozen predictions")
    if archive=="parent":
        if not d.slot.dt.year.isin([2020,2023]).all():raise ValueError("wrong old test years")
    elif not d.slot.dt.year.eq(2019).all():raise ValueError("wrong 2019 year")
    d["archive"]=archive
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    return d

def run(parent,transfer,regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);transfer=pathlib.Path(transfer)
    spec=json.loads((parent/"summary.json").read_text())
    trspec=json.loads((transfer/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or spec["versions"]!=versions:
        raise ValueError("parent model/runtime mismatch")
    if trspec["status"]!="frozen_ml_2019_transfer" or trspec["parent_run"]!=49044492743:
        raise ValueError("2019 parent mismatch")
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong training plan")
    a,g=load(regional,2024),load(globaltrain,2024)
    ids={str(v["id"]) for v in plan["sites"]}
    if not set(a.STATION)<=ids:raise ValueError("regional fit provenance")
    a,g,combined,_=combine(a,g[~g.STATION.isin(ids)])
    a,combined=[supported(prepare(v)) for v in (a,combined)]
    frozen=joblib.load(parent/"models.joblib")
    # Freeze every gate before opening the external prediction tables.
    gates={};report=dict(status="retrospective_context_probability_mixture",versions=versions,
        parent_run=49044492743,transfer_run=49044928646,shrink_rows=SHRINK_ROWS,
        folds=FOLDS,fit={},evaluations={},
        warning="All weights use 2024 calibration OOF only. Architecture motivated by inspected historical test results; all evaluated panels retrospective, not independent confirmation. The physical component is a modeled proximity proxy. No annual exposure or ecological release.")
    for regime,mm in frozen.items():
        for scope,bundle in mm.items():
            key=regime+":"+scope
            source=a if scope=="regional" else combined
            ca=source[source.nominal_illumination.eq(regime)&source.split.eq("cal")].copy()
            orig=spec["regimes"][regime]["scopes"][scope]["cal"]
            if counts(ca)!=orig:raise ValueError("calibration role replay mismatch "+key)
            oof,rec=crossfit_calibration(bundle,ca)
            report["fit"][key]=rec
            if oof is None:continue
            gates[key]={m:fit_gate(oof,m) for m in LEARNERS}
            rec["gates"]=gates[key]
            print(json.dumps(dict(fit_key=key,fit=rec),allow_nan=False),flush=True)
    (out/"gates.json").write_text(json.dumps(gates,indent=2,allow_nan=False))
    old=read_predictions(parent/"predictions.csv.gz","parent")
    new=read_predictions(transfer/"predictions.csv.gz","2019")
    ext=pd.concat([old,new],ignore_index=True)
    if set(ext.STATION)&(ids|set(combined.STATION)):raise ValueError("test station overlap")
    tables=[]
    for (archive,panel,regime,scope),z in ext.groupby(["archive","panel","regime","scope"],sort=True):
        key=regime+":"+scope;label=":".join((archive,panel,regime,scope))
        if key not in gates:
            report["evaluations"][label]={"status":"blocked_gate_fit"};continue
        z=z.copy()
        for m in LEARNERS:z=add_mixture(z,m,gates[key][m])
        z["context"]=context(z)
        prev=spec["regimes"][regime]["reference_prevalence"]
        names=[PHYS]+list(LEARNERS)+[pre+m for m in LEARNERS for pre in ("half_","global_","context_")]
        groups={"all":z,"elevation_ge500":z[z.ELEVATION.ge(500)],
            "elevation_ge1500":z[z.ELEVATION.ge(1500)],
            "direct_height":z[z.era5_lwc_at_2m.notna()],
            "unbracketed":z[z.era5_lwc_at_2m.isna()]}
        rec={"status":"evaluated_reused_predictions","groups":{}}
        for group,d in groups.items():
            v=dict(counts=counts(d),gate=enough(d,30),models={},paired={})
            rec["groups"][group]=v
            if not len(d):continue
            v["models"]={m:score(d,"p_"+m,prev) for m in names}
            if v["gate"] and group in ("all","elevation_ge1500"):
                for m in LEARNERS:
                    for x,y in [(m,"context_"+m),("global_"+m,"context_"+m),(PHYS,"context_"+m)]:
                        v["paired"][x+"__"+y]={k:dict(brier=paired_delta(d,"p_"+x,"p_"+y,k,draws=400),
                            auc=auc_delta(d,"p_"+x,"p_"+y,k,draws=400)) for k in ("STATION","day","transfer_block")}
        report["evaluations"][label]=rec
        tables.append(z[["STATION","slot","fog","ELEVATION","archive","panel","regime","scope","context"]+
                        ["p_"+m for m in names]+["w_context_"+m for m in LEARNERS]])
        compact={k:dict(counts=v["counts"],gate=v["gate"],models={m:dict(
            auc=r.get("metrics",{}).get("roc_auc"),bss=r.get("metrics",{}).get("brier_skill"),
            rho=r.get("station_rank",{}).get("spearman")) for m,r in v["models"].items()},
            paired={n:pair["STATION"] for n,pair in v["paired"].items()}) for k,v in rec["groups"].items()}
        print(json.dumps(dict(evaluation=label,groups=compact),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","transfer","regional","globaltrain","trainplan","out"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
