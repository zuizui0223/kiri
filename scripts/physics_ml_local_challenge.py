"""ML-v0.8: frozen physics/ML models on the strict 2021 co-cell challenge.

Outcome-conditioned positive-negative pairs ONLY. No probability calibration,
marginal AUC, prevalence, duration or fine-resolution product inference.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import scipy,sklearn,xgboost as xgb,joblib
from scripts.weather_only_transfer import load,SETS
from scripts.physics_ml_residual import prepare,supported,predict_all,MODELS
from scripts.geographic_augmentation import combine
from scripts.physics_ml_context_gate import add_mixture
from scripts.satellite_station_panel import heldout
from scripts.satellite_subgrid_audit import pair_rows,variants,group_counts,bootstrap_means,solar_regime
from scripts.fresh_global_calendar import blocks
from scripts.external_profile_benchmark import counts

KEYS=["STATION","slot"]
CELL=["slot","cell_lat","cell_lon"]
LEARNERS=("hgb","xgb","xgb_offset")

def report_pairs(p,names,contrasts):
    r=group_counts(p)
    r["passes_pair_gate"]=r["mixed_column_times"]>=30 and r["days"]>=10 and r["positive_stations"]>=10
    if not len(p):return r
    c=[n+"_concordance" for n in names]
    z=p.groupby(CELL)[c].mean().reset_index()
    z["day"]=z.slot.dt.strftime("%Y-%m-%d")
    z["cell_block"]=blocks(((z.cell_lon+180)%360)-180,z.cell_lat)
    r["mean_cell_concordance"]={n:float(z[n+"_concordance"].mean()) for n in names}
    r["contrasts"]={}
    for a,b in contrasts:
        if a not in names or b not in names:continue
        z["gain"]=z[b+"_concordance"]-z[a+"_concordance"]
        r["contrasts"][a+"__"+b]=dict(delta=float(z.gain.mean()),
              day=bootstrap_means(z,"gain","day"),block=bootstrap_means(z,"gain","cell_block"))
    return r

def site_block(d):
    return pd.Series(blocks(d.LONGITUDE,d.LATITUDE),index=d.index)

def run(parent,gate,challenge,regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent,gate,challenge=map(pathlib.Path,(parent,gate,challenge))
    p=json.loads((parent/"summary.json").read_text())
    c=json.loads((gate/"summary.json").read_text())
    g=json.loads((gate/"gates.json").read_text())
    old=json.loads((challenge/"metrics.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if p["status"]!="exploratory_physics_ml_offset_benchmark" or p["versions"]!=versions:raise ValueError("frozen model/runtime")
    if c["status"]!="retrospective_context_probability_mixture" or c["parent_run"]!=49044492743:raise ValueError("gate provenance")
    if old["status"]!="independent_mixed_cell_rank_challenge_not_probability_calibration" or old["source_train_run"]!=48977007071 or old["challenge_selection_run"]!=48978002447:
        raise ValueError("wrong original pair archive")
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong training plan")
    a,b=load(regional,2024),load(globaltrain,2024)
    ids={str(v["id"]) for v in plan["sites"]}
    if not set(a.STATION)<=ids:raise ValueError("regional plan mismatch")
    _,_,combined,_=combine(a,b[~b.STATION.isin(ids)])
    bundle=joblib.load(parent/"models.joblib")
    d=pd.read_csv(challenge/"challenge_predictions_for_ranking_only.csv.gz",dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2021).all() or not d.split.eq("test").all() or not d.fog.isin([0,1]).all():
        raise ValueError("invalid challenge data")
    if set(d.STATION)&ids or set(d.block)&set(a.block) or not d.block.map(heldout).all():
        raise ValueError("regional training leakage")
    # Preserve the parent's principal pairs and verify archived counts before
    # imposing our additional common weather/nominal illumination filters.
    for k in set(sum(SETS.values(),[])):
        d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d["nominal_illumination"]=solar_regime(d)
    d=prepare(d)
    report=dict(status="retrospective_frozen_ml_within_native_cell_ranking",parent_run=49044492743,
        gate_run=49047380313,challenge_run=48978403073,regimes={},
        warning="Outcome-selected strict 2021 challenge, previously inspected for earlier models. Paired conditional ranking only. No marginal AUC or Brier, no probability/frequency or native-pixel truth. Geometry and coarse-height features may vary within a column. Different-pixel comparisons do not establish satellite or 90m physical resolution. Separate day/block sensitivity; no independent causal claim.")
    tables=[]
    for regime,q0 in d.groupby("challenge_regime"):
        rr=dict(parent_rows=counts(q0),scopes={})
        report["regimes"][regime]=rr
        previous=["p_era5","p_satellite","p_era5_thermal"]+(["p_era5_thermal_reflectance"] if regime=="day" else [])
        p0=variants(pair_rows(q0,previous,actual=True),actual=True)["within_10min_different_satellite_pixel"]
        prior=old["regimes"][regime]["actual_pair_support"]["within_10min_different_satellite_pixel"]
        if group_counts(p0)!=prior:raise ValueError("archived principal pair mismatch")
        rr["original_principal"]=report_pairs(p0,previous,[])
        q=supported(q0[q0.nominal_illumination.eq(regime)])
        rr["common_rows_before_geographic_filter"]=counts(q)
        if regime not in bundle:continue
        for scope,model in bundle[regime].items():
            v=q.copy()
            if scope=="augmented":
                # Exclude any blocks/IDs from source 2024 inputs, even if
                # unused after role/support filters. Drop all affected stations.
                train_blocks=set(site_block(b))|set(site_block(a))
                bad=v.STATION.isin(set(combined.STATION)|ids)|site_block(v).isin(train_blocks)
                bad_ids=set(v.loc[bad,"STATION"])
                v=v[~v.STATION.isin(bad_ids)].copy()
            sr=dict(counts=counts(v),removed_rows=len(q)-len(v),subsets={})
            rr["scopes"][scope]=sr
            if not len(v):continue
            # Do not overwrite historical V0.30 predictions.
            raw=predict_all(model,v)
            for k,w in raw.items():v["p_ml_"+k]=w
            for name in LEARNERS:
                v["p_ml_half_"+name]=.5*v.p_ml_physics_calibrated+.5*v["p_ml_"+name]
                if regime+":"+scope in g:
                    weight=g[regime+":"+scope][name]["global_weight"]
                    v["p_ml_global_"+name]=(1-weight)*v.p_ml_physics_calibrated+weight*v["p_ml_"+name]
            names=previous+["p_ml_"+k for k in MODELS]+["p_ml_half_"+k for k in LEARNERS]+[
                "p_ml_global_"+k for k in LEARNERS if "p_ml_global_"+k in v]
            contrasts=[("p_era5","p_ml_hgb"),("p_satellite","p_ml_hgb"),
                ("p_ml_physics_calibrated","p_ml_half_hgb"),("p_ml_hgb","p_ml_half_hgb"),
                ("p_ml_xgb","p_ml_xgb_offset"),("p_ml_xgb_offset","p_ml_half_xgb_offset")]
            contrasts += [("p_ml_"+k,"p_ml_global_"+k) for k in LEARNERS]
            pp=pair_rows(v,names,actual=True)
            sub=variants(pp,actual=True)
            principal=sub["within_10min_different_satellite_pixel"]
            sub["different_pixel_ge4km_le100m"]=principal[principal.distance_km.ge(4)&principal.elevation_difference_m.le(100)]
            neg=principal.merge(v[KEYS+["visibility_m"]],left_on=["neg_station","slot"],right_on=KEYS,how="left",validate="many_to_one")
            sub["different_pixel_negative_visibility_ge5000"]=neg[neg.visibility_m.ge(5000)]
            for k,z in sub.items():sr["subsets"][k]=report_pairs(z,names,contrasts)
            if len(pp):tables.append(pp.assign(regime=regime,scope=scope))
            print(json.dumps(dict(regime=regime,scope=scope,rows=sr["counts"],removed_rows=sr["removed_rows"],
                original=rr["original_principal"],principal=sr["subsets"]["within_10min_different_satellite_pixel"],
                elevation_matched=sr["subsets"]["within_10min_elevation_matched_different_satellite_pixel"]),allow_nan=False),flush=True)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"conditional_rank_pairs.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","gate","challenge","regional","globaltrain","trainplan","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
