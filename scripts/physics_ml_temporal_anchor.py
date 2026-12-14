"""ML-v0.3: preserve the physical sampled-site mean, redistribute in time.

The original 2020 metadata calendar was queried independently of fog labels.
The site intercept is derived from model outputs ONLY, not observed prevalence.
No new fit, tuning, or claim of annual climatological exposure.
"""
import argparse,json,pathlib
import joblib
import numpy as np
import pandas as pd
import scipy,sklearn,xgboost as xgb
from scipy.optimize import brentq
from scipy.special import expit,logit
from scripts.physics_ml_residual import (
    prepare,supported,predict_all,MODELS,station_rank,auc_delta)
from scripts.weather_only_transfer import load,SETS
from scripts.label_free_exposure import query_plan,align_labels
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import auc_parts,brier_parts
from kiri.exposure_bounds import summarize_stations,summarize
from kiri.probability_diagnostics import calibration_diagnostics

KEYS=["STATION","slot"]
LEARNERS=("hgb","xgb","xgb_offset")

def anchor_probability(p,target):
    """Preserve event ranking by a constant logit shift, match mean exactly."""
    p=np.asarray(p,float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<=0)|(p>=1)):
        raise ValueError("strictly interior finite event probabilities required")
    if not 0<target<1:raise ValueError("interior target required")
    z=logit(p)
    a=logit(target)
    f=lambda b:float(expit(z+b).mean()-target)
    # Analytic brackets: all entries below/above the target, respectively.
    shift=brentq(f,a-z.max()-1.,a-z.min()+1.,xtol=1e-12)
    q=expit(z+shift)
    if abs(q.mean()-target)>1e-10:raise RuntimeError("anchor mean mismatch")
    return q,float(shift)

def construct(frame,scores):
    """No labels allowed. Calculate means on identical supported calendar rows.
    Anchor only where >=30 predictions and >=80% of scheduled times exist.
    Missing weather scores and ineligible sites remain unresolved.
    """
    if "fog" in frame or "fog" in scores:raise ValueError("label-free input required")
    if frame.duplicated(KEYS).any() or scores.duplicated(KEYS).any():raise ValueError("duplicate keys")
    pc=["p_"+k for k in MODELS]
    d=frame.merge(scores[KEYS+pc],on=KEYS,how="left",validate="one_to_one")
    ok=d[pc].notna().all(axis=1)
    if (d[pc].notna().any(axis=1)&~ok).any():raise ValueError("unequal model support")
    for k in pc:
        if not d.loc[ok,k].between(0,1,inclusive="neither").all():raise ValueError("invalid probability "+k)
    d["weather_supported"]=ok
    n=d.groupby("STATION").slot.transform("size")
    k=d.groupby("STATION").weather_supported.transform("sum")
    d["anchor_eligible"]=(k>=30)&(k>=.8*n)
    d["p_site_physics_mean"]=np.nan
    for m in LEARNERS:
        d["p_anchor_"+m]=np.nan
        d["p_halfanchor_"+m]=np.nan
        d["shift_"+m]=np.nan
    d["p_site_hgb_mean"]=np.nan
    for _,g in d[d.anchor_eligible&ok].groupby("STATION",sort=True):
        ix=g.index
        mu=float(g.p_physics_calibrated.mean())
        d.loc[ix,"p_site_physics_mean"]=mu
        d.loc[ix,"p_site_hgb_mean"]=float(g.p_hgb.mean())
        for m in LEARNERS:
            p=g["p_"+m].to_numpy()
            q,shift=anchor_probability(p,mu)
            h,_=anchor_probability(p,.5*mu+.5*p.mean())
            d.loc[ix,"p_anchor_"+m]=q
            d.loc[ix,"p_halfanchor_"+m]=h
            d.loc[ix,"shift_"+m]=shift
    return d

def score(d,p,prev):
    r=dict(counts=counts(d),passes_label_gate=enough(d,30))
    if not len(d):return r
    r["metrics"]=metrics(d.fog,d[p],prev)
    r["calibration"]=calibration_diagnostics(d.fog,d[p])
    r["station_rank"]=station_rank(d,p)
    if enough(d,30):
        r["within_station"]=auc_parts(d,p,"STATION")
        r["station_brier"]=brier_parts(d,p,"STATION")[0]
    return r

def run(parent,planroot,queries,calendar,regional,globaltrain,trainplan,replay,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);cal=pathlib.Path(calendar)
    spec=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or versions!=spec["versions"]:
        raise ValueError("frozen parent/runtime mismatch")
    model=joblib.load(parent/"models.joblib")["night"]
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    if p!=json.loads((cal/"plan.json").read_text()):raise ValueError("calendar provenance mismatch")
    frame=query_plan(p)
    paths=sorted(pathlib.Path(queries).rglob("surface_queries.csv.gz"))
    if len(paths)!=4:raise ValueError("four archived label-free weather shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str},low_memory=False) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if "fog" in d or d.duplicated(KEYS).any():raise ValueError("weather must be label-free and unique")
    fields=["LONGITUDE","LATITUDE","ELEVATION"]
    chk=d[KEYS+fields].merge(frame[KEYS+fields],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for f in fields:
        if not np.allclose(chk[f],chk[f+"_plan"],rtol=0,atol=1e-10):raise ValueError("geometry mismatch "+f)
    for f in set(sum(SETS.values(),[])):
        d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d=supported(prepare(d))
    trainplan=json.loads(pathlib.Path(trainplan).read_text())
    if trainplan["year"]!=2024:raise ValueError("wrong training plan")
    ids={str(x["id"]) for x in trainplan["sites"]}
    a,g=load(regional,2024),load(globaltrain,2024)
    g=g[~g.STATION.isin(ids)].copy()
    _,_,combined,_=combine(a,g)
    if set(frame.STATION)&(ids|set(combined.STATION)):raise ValueError("training site overlap")
    # Replay the frozen serialized candidates on exact old historical inputs;
    # labels are used only to verify alignment, never to fit or anchor.
    old=supported(prepare(load(replay,2020)))
    old=old[old.nominal_illumination.eq("night")]
    pred=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    pred.slot=pd.to_datetime(pred.slot,utc=True,errors="raise")
    report=dict(status="label_free_site_mean_temporal_anchor_diagnostic",parent_run=49044492743,
        weather_run=49043420360,planned_slots=len(frame),weather_supported=len(d),versions=versions,
        warning="Reused 2020 historical labels; no independent confirmation or model fitting. Site means are on the fixed sampled calendar, not annual climatology. Mean anchoring uses no observation labels. Geometry-mismatched labels excluded. Model and observation bounds are missingness ranges, not calibrated uncertainty. No spatial resolution or ecology release.",
        scopes={})
    full_tables=[];stations=[]
    for scope,bundle in model.items():
        prior=pred[pred.scope.eq(scope)&pred.panel.eq("regional_2020")&pred.regime.eq("night")]
        rr=old.merge(prior[KEYS+["fog"]+["p_"+k for k in MODELS]],on=KEYS,how="inner",
                validate="one_to_one",suffixes=("","_saved"))
        if len(rr)!=len(prior) or not rr.fog.eq(rr.fog_saved).all():raise ValueError("historical replay alignment")
        replay_errors={}
        for k,v in predict_all(bundle,rr).items():
            err=float(np.max(abs(v-rr["p_"+k])))
            if err>1e-6:raise ValueError("frozen model replay failed "+k)
            replay_errors[k]=err
        q=d[KEYS].copy()
        for k,v in predict_all(bundle,d).items():q["p_"+k]=v
        # The complete scoring and anchoring pass is label-free.
        full=construct(frame,q)
        full=align_labels(full,cal)
        full["transfer_block"]=(np.floor(full.LONGITUDE/2).astype(int).astype(str)+":"+
                                np.floor(full.LATITUDE/2).astype(int).astype(str))
        names=["physics_calibrated","hgb","xgb","xgb_offset","site_physics_mean","site_hgb_mean"]+[
            pre+m for m in LEARNERS for pre in ("anchor_","halfanchor_")]
        z=full[full.fog.notna()&full.weather_supported&full.anchor_eligible].copy()
        rec=dict(replay_max_abs_error=replay_errors,
                 eligible_stations=int(full.loc[full.anchor_eligible,"STATION"].nunique()),
                 planned_stations=int(full.STATION.nunique()),known_labels=int(full.fog.notna().sum()),
                 eligible_known_rows=counts(z),
                 eligible_label_fraction=len(z)/int(full.fog.notna().sum()) if full.fog.notna().any() else None,
                 models={},paired={},calendar={})
        report["scopes"][scope]=rec
        prev=spec["regimes"]["night"]["reference_prevalence"]
        for k in names:
            col="p_"+k
            if not z[col].notna().all():raise ValueError("unequal anchor evaluation rows")
            rec["models"][k]=score(z,col,prev)
            v=full[KEYS+["fog",col,"anchor_eligible"]].rename(columns={col:"p"})
            # Baselines use precisely the same site and slot support.
            v["p"]=v.p.where(v.anchor_eligible)
            v["supported"]=v.p.notna()
            st=summarize_stations(v)
            rec["calendar"][k]=summarize(st)
            stations.append(st.assign(scope=scope,model=k))
        if enough(z,30):
            for m in LEARNERS:
                for pre in ("anchor_","halfanchor_"):
                    a,b="p_"+m,"p_"+pre+m
                    rec["paired"][m+"__"+pre+m]={k:dict(brier=paired_delta(z,a,b,k,draws=400),
                        auc=auc_delta(z,a,b,k)) for k in ("STATION","day","transfer_block")}
        full_tables.append(full.assign(scope=scope))
        compact={k:dict(auc=v.get("metrics",{}).get("roc_auc"),
            bss=v.get("metrics",{}).get("brier_skill"),
            site_rho=v.get("station_rank",{}).get("spearman"),
            within=v.get("within_station",{}).get("within_auc"),
            site_bias=v.get("station_brier",{}).get("group_mean_bias_squared"),
            full_calendar_rank=rec["calendar"][k].get("rate_diagnostics",{}).get("supported_mean_vs_known_observed_rho"))
            for k,v in rec["models"].items()}
        print(json.dumps(dict(scope=scope,eligible_stations=rec["eligible_stations"],
            known_labels=rec["known_labels"],eligible_known_rows=rec["eligible_known_rows"],
            models=compact,paired=rec["paired"]),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.concat(full_tables,ignore_index=True).to_csv(out/"calendar_predictions.csv.gz",index=False)
    pd.concat(stations,ignore_index=True).to_csv(out/"station_exposure.csv.gz",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","planroot","queries","calendar","regional","globaltrain","trainplan","replay","out"):
        p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
