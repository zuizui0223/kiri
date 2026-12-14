"""ML-v0.7: matched-complexity calibration controls across archived panels.

No base-model refitting. Fit mixture weights from the original 2024 date-OOF
calibration predictions only; then compare frozen candidates on matched rows.
All test panels have been inspected previously, so this is diagnostic.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,scipy,sklearn,xgboost as xgb
from scripts.weather_only_transfer import load
from scripts.geographic_augmentation import combine
from scripts.physics_ml_residual import prepare,supported
from scripts.physics_ml_context_gate import crossfit_calibration,weight
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import brier_parts,auc_parts
from kiri.exposure_bounds import summarize_stations,summarize
from scripts.physics_ml_shrinkage_audit import rank_delta

KEYS=["STATION","slot"]
LEARNERS=("hgb","xgb","xgb_offset")
PHYS="p_physics_calibrated"
DRAWS=800

def cluster_gain(d,a,b,group):
    """Paired row-weighted Brier difference; aggregate clusters before bootstrap."""
    if d[group].isna().any():raise ValueError("missing cluster")
    v=((d[a]-d.fog)**2-(d[b]-d.fog)**2)
    z=pd.DataFrame({"cluster":d[group],"gain":v}).groupby("cluster").gain.agg(["sum","size"])
    n=len(z)
    if n<2:return dict(clusters=n,estimate=float(v.mean()),interval=None)
    rng=np.random.default_rng(171)
    draws=[]
    s=z["sum"].to_numpy();k=z["size"].to_numpy()
    for _ in range(DRAWS):
        ii=rng.integers(0,n,n)
        draws.append(float(s[ii].sum()/k[ii].sum()))
    return dict(clusters=n,estimate=float(v.mean()),interval=np.quantile(draws,[.025,.975]).tolist())

def fit_controls(oof,rate,old):
    if not oof.slot.dt.year.eq(2024).all() or not oof.split.eq("cal").all():
        raise ValueError("not original calibration rows")
    y=oof.fog.to_numpy();p=oof[PHYS].to_numpy()
    pm=float(p.mean())
    controls=dict(training_rate=float(rate),oof_physics_mean=pm,learners={})
    for name in LEARNERS:
        q=oof["p_"+name].to_numpy()
        wp=weight(y,p,q)
        if not np.isclose(wp,old[name]["global_weight"],rtol=0,atol=1e-10):
            raise ValueError("V0.4 common weight replay failed "+name)
        controls["learners"][name]=dict(physical=wp,
             constant_prior=weight(y,np.full(len(q),rate),q),
             constant_physmean=weight(y,np.full(len(q),pm),q))
    controls["hgb_xgb_weight_on_xgb"]=weight(y,oof.p_hgb,oof.p_xgb)
    return controls

def make_predictions(d,name,c):
    d=d.copy()
    p=d[PHYS];q=d["p_"+name]
    if not p.isna().equals(q.isna()) or not q.isna().equals(d.p_hgb.isna()) or not q.isna().equals(d.p_xgb.isna()):
        raise ValueError("unequal support")
    ok=q.notna()
    for k in (PHYS,"p_"+name,"p_hgb","p_xgb"):
        if not d.loc[ok,k].between(0,1).all():raise ValueError("invalid probability "+k)
    w=c["learners"][name]
    r=c["training_rate"];m=c["oof_physics_mean"]
    blend=lambda a,b,u:((1-u)*a+u*b).where(ok)
    d["pure"]=q
    d["half_physics"]=blend(p,q,.5)
    d["half_prior"]=blend(r,q,.5)
    d["opt_physics"]=blend(p,q,w["physical"])
    d["same_weight_prior"]=blend(r,q,w["physical"])
    d["opt_prior"]=blend(r,q,w["constant_prior"])
    d["opt_physmean"]=blend(m,q,w["constant_physmean"])
    d["ml_ensemble"]=blend(d.p_hgb,d.p_xgb,c["hgb_xgb_weight_on_xgb"])
    return d

NAMES=("pure","half_physics","half_prior","opt_physics","same_weight_prior",
       "opt_prior","opt_physmean","ml_ensemble")
CONTRASTS=(("pure","half_physics"),("half_prior","half_physics"),
           ("pure","opt_physics"),("same_weight_prior","opt_physics"),
           ("opt_prior","opt_physics"),("opt_physmean","opt_physics"),
           ("ml_ensemble","opt_physics"))

def assess(d,prev,full):
    q=d[d.fog.notna()&d.pure.notna()].copy()
    r=dict(counts=counts(q),gate=enough(q,30),models={},contrasts={})
    if not len(q):return r
    stats={}
    for k in NAMES:
        if not q[k].notna().all():raise ValueError("unequal model support")
        b,s=brier_parts(q,k,"STATION")
        z=s[s.n>=30];stats[k]=z
        rho=None
        if len(z)>=3 and z.observed.nunique()>1 and z.predicted.nunique()>1:
            rho=float(scipy.stats.spearmanr(z.observed,z.predicted).statistic)
        r["models"][k]=dict(metrics=metrics(q.fog,q[k],prev),
             within_station=auc_parts(q,k,"STATION"),station_brier=b,
             rank=dict(stations=len(z),rho=rho))
    if r["gate"]:
        for a,b in CONTRASTS:
            x,y=r["models"][a]["station_brier"],r["models"][b]["station_brier"]
            g=stats[a];h=stats[b]
            if not g.STATION.equals(h.STATION):raise ValueError("unmatched sites")
            r["contrasts"][a+"__"+b]=dict(
                brier_gain=x["brier"]-y["brier"],
                station_mean_gain=x["group_mean_bias_squared"]-y["group_mean_bias_squared"],
                centered_gain=x["centered_error"]-y["centered_error"],
                equal_station_gain=x["equal_group_brier"]-y["equal_group_brier"],
                clusters={k:cluster_gain(q,a,b,k) for k in ("STATION","day","transfer_block")},
                site_rank_delta=rank_delta(g.predicted,h.predicted,g.observed))
    if full:
        s={}
        for k in NAMES:
            v=d[KEYS+["fog",k]].rename(columns={k:"p"})
            v["supported"]=v.p.notna()
            s[k]=summarize_stations(v)
        ref=s["pure"]
        eligible=ref.n_known.ge(30)&ref.n_model.gt(0)
        r["calendar"]={}
        for k,v in s.items():
            if not v.STATION.equals(ref.STATION):raise ValueError("calendar site mismatch")
            r["calendar"][k]=summarize(v)
        r["calendar_rank_contrasts"]={}
        for a,b in CONTRASTS:
            r["calendar_rank_contrasts"][a+"__"+b]=rank_delta(
                s[a].loc[eligible,"score_raw_available_mean"],
                s[b].loc[eligible,"score_raw_available_mean"],ref.loc[eligible,"observed_known_mean"])
    return r

def read(path,kind):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if kind=="fresh":
        if not d.slot.dt.year.eq(2018).all():raise ValueError("wrong fresh year")
        d["panel"]="fresh2018";d["regime"]="night";d["transfer_block"]=d.block
    else:
        years=[2020,2023] if kind=="parent" else [2019]
        if not d.slot.dt.year.isin(years).all():raise ValueError("wrong historical years")
        if d.fog.isna().any():raise ValueError("unknown labels in matched archive")
    if d.duplicated(["panel","regime","scope"]+KEYS).any() or not d.fog.dropna().isin([0,1]).all():
        raise ValueError("bad archived keys")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    return d[d.regime.eq("night")].copy()

def run(parent,context,transfer,fresh,regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent,context,transfer,fresh=map(pathlib.Path,(parent,context,transfer,fresh))
    p=json.loads((parent/"summary.json").read_text())
    c=json.loads((context/"summary.json").read_text())
    g=json.loads((context/"gates.json").read_text())
    t=json.loads((transfer/"summary.json").read_text())
    f=json.loads((fresh/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if p["status"]!="exploratory_physics_ml_offset_benchmark" or p["versions"]!=versions:
        raise ValueError("wrong frozen model/runtime")
    if c["status"]!="retrospective_context_probability_mixture" or c["parent_run"]!=49044492743:
        raise ValueError("wrong gate provenance")
    if t["status"]!="frozen_ml_2019_transfer" or t["parent_run"]!=49044492743:
        raise ValueError("wrong transfer provenance")
    if f["status"]!="frozen_2018_night_transfer" or f["parent_run"]!=49044492743 or f["gate_run"]!=49047380313:
        raise ValueError("wrong fresh provenance")
    a,b=load(regional,2024),load(globaltrain,2024)
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong training plan")
    ids={str(x["id"]) for x in plan["sites"]}
    if not set(a.STATION)<=ids:raise ValueError("wrong regional fit provenance")
    a,b,combined,_=combine(a,b[~b.STATION.isin(ids)])
    a,combined=[supported(prepare(x)) for x in (a,combined)]
    bundle=joblib.load(parent/"models.joblib")["night"]
    fitted={}
    for scope,base in bundle.items():
        source=a if scope=="regional" else combined
        v=source[source.nominal_illumination.eq("night")]
        tr=v[v.split.eq("train")];ca=v[v.split.eq("cal")]
        spec=p["regimes"]["night"]["scopes"][scope]
        if counts(tr)!=spec["train"] or counts(ca)!=spec["cal"]:raise ValueError("original role mismatch")
        oof,rec=crossfit_calibration(base,ca)
        if oof is None:continue
        fitted[scope]=fit_controls(oof,float(tr.fog.mean()),g["night:"+scope])
        print(json.dumps(dict(scope=scope,weights=fitted[scope]),allow_nan=False),flush=True)
    (out/"frozen_controls.json").write_text(json.dumps(fitted,indent=2,allow_nan=False))
    # No external prediction tables opened before the controls are frozen.
    d0=read(parent/"predictions.csv.gz","parent")
    d1=read(transfer/"predictions.csv.gz","transfer")
    d2=read(fresh/"predictions.csv.gz","fresh")
    if len(d2)!=f["planned_slots"]*len(f["scopes"]):raise ValueError("full calendar mismatch")
    d=pd.concat([d0,d1,d2],ignore_index=True)
    if set(d.STATION)&(ids|set(combined.STATION)):raise ValueError("training site overlap")
    report=dict(status="retrospective_matched_complexity_controls",fitted=fitted,evaluations={},
        primary="augmented night HGB: opt_physics vs opt_prior, opt_physmean and ML-only ensemble",
        warning="All weights estimated in 2024 only. All external panels already inspected; separate panels, no pooled p-value, no independent confirmation. 2019 panels may overlap. Only 2018 is a label-independent scheduled frame. Physical proximity uses same model fields as ML, so gains are complementary functional structure, not independent physical observations or causal proof. No annual/fine-grid claim.")
    prev=p["regimes"]["night"]["reference_prevalence"]
    for (panel,scope),v in d.groupby(["panel","scope"],sort=True):
        if scope not in fitted:continue
        for name in LEARNERS:
            z=make_predictions(v,name,fitted[scope])
            for group,q in [("all",z),("high1500",z[z.ELEVATION.ge(1500)])]:
                key=":".join((panel,scope,name,group))
                r=assess(q,prev,panel=="fresh2018")
                report["evaluations"][key]=r
                print(json.dumps(dict(evaluation=key,counts=r["counts"],gate=r["gate"],
                     models={k:dict(auc=m["metrics"].get("roc_auc"),bss=m["metrics"].get("brier_skill"),
                       rho=m["rank"]["rho"],calendar_rho=r.get("calendar",{}).get(k,{}).get("rate_diagnostics",{}).get("raw_mean_vs_known_observed_rho"))
                       for k,m in r["models"].items()},
                     contrasts={k:dict(gain=m["brier_gain"],mean=m["station_mean_gain"],centered=m["centered_gain"],
                       equal_station=m["equal_station_gain"],site=m["clusters"]["STATION"]) for k,m in r["contrasts"].items()},
                     calendar_rank=r.get("calendar_rank_contrasts")),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","context","transfer","fresh","regional","globaltrain","trainplan","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
