"""V0.30 independent 2021 mixed-cell challenge, fixed V0.26 train/cal recipe.
This outcome-conditioned sample is ONLY for paired discrimination, not
probability calibration, prevalence, marginal Brier, or fine-pixel truth.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.satellite_increment import merge_pairs,WEATHER,REQUIRED,GEOM,T,D
from scripts.external_profile_benchmark import counts,enough
from scripts.satellite_station_panel import heldout
from scripts.satellite_subgrid_audit import pair_rows,variants,group_counts,summarize,bootstrap_means

def supported(d,regime,challenge=False):
    optical=D if regime=="day" else []
    ill=d.solar_elevation_deg.ge(10) if regime=="day" else d.solar_elevation_deg.le(-5)
    ok=ill&d.sat_seen.eq(True)&d.obs_scan_delta_min.le(30)&d.fog.isin([0,1])
    if challenge:ok &= d.illumination.eq(regime)
    return d[ok].dropna(subset=REQUIRED+GEOM+T+optical).copy()

def validate_parent(a,b):
    if not a.slot.dt.year.eq(2024).all() or not b.slot.dt.year.eq(2021).all():raise ValueError("wrong frozen years")
    if set(a.STATION)&set(b.STATION) or set(a.block)&set(b.block):raise ValueError("station/block overlap")
    if a.block.map(heldout).any() or not b.block.map(heldout).all():raise ValueError("wrong spatial split")
    if not a.split.isin(["train","cal"]).all() or not b.split.eq("test").all():raise ValueError("role mismatch")
    if a.groupby("day").split.nunique().max()>1:raise ValueError("training date leakage")
    if a.duplicated(["STATION","slot"]).any() or b.duplicated(["STATION","slot"]).any():raise ValueError("duplicate keys")

def sets_for(regime):
    optical=D if regime=="day" else []
    sets={"era5":WEATHER,"satellite":GEOM+T+optical,"era5_thermal":WEATHER+T}
    if optical:sets["era5_thermal_reflectance"]=WEATHER+T+optical
    return sets

def fit_fixed(tr,ca,features):
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,
           l2_regularization=5,early_stopping=False,random_state=12).fit(tr[features],tr.fog)
    def raw(x):return logit(np.clip(model.predict_proba(x[features])[:,1],1e-6,1-1e-6)).reshape(-1,1)
    calmodel=LogisticRegression(C=1.).fit(raw(ca),ca.fog)
    return model,calmodel

def predict(model,cal,features,q):
    raw=logit(np.clip(model.predict_proba(q[features])[:,1],1e-6,1-1e-6)).reshape(-1,1)
    return cal.predict_proba(raw)[:,1]

def eligible(p):
    r=group_counts(p)
    return r["mixed_column_times"]>=30 and r["days"]>=10 and r["positive_stations"]>=10

def pair_variants(p,te):
    v=variants(p,actual=True)
    distinct=v["within_10min_different_satellite_pixel"]
    v["within_10min_different_pixel_ge4km_le100m"]=distinct[distinct.distance_km.ge(4)&distinct.elevation_difference_m.le(100)]
    strong=distinct.merge(te[["STATION","slot","visibility_m"]],left_on=["neg_station","slot"],right_on=["STATION","slot"],how="left",validate="many_to_one")
    v["different_pixel_negative_visibility_ge5000"]=strong[strong.visibility_m.ge(5000)]
    return v

def incremental_pair_summary(p,left,right):
    if not len(p):return None
    g=p.groupby(["slot","cell_lat","cell_lon"])[[left+"_concordance",right+"_concordance"]].mean().reset_index()
    g["gain"]=g[right+"_concordance"]-g[left+"_concordance"]
    g["day"]=g.slot.dt.strftime("%Y-%m-%d")
    g["cell_block"]=[f"{int(np.floor(((x+180)%360-180)/2))}:{int(np.floor(y/2))}" for y,x in zip(g.cell_lat,g.cell_lon)]
    return dict(mean=float(g.gain.mean()),day_cluster=bootstrap_means(g,"gain","day"),block_cluster=bootstrap_means(g,"gain","cell_block"))

def run(train,challenge,sat_train,sat_challenge,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=merge_pairs(train,sat_train);b=merge_pairs(challenge,sat_challenge)
    validate_parent(a,b)
    for x in (a,b):
        for f in set(WEATHER+T+D):x[f]=pd.to_numeric(x[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    report=dict(status="independent_mixed_cell_rank_challenge_not_probability_calibration",source_train_run=48977007071,
      challenge_selection_run=48978002447,regimes={},parent_rows={"train_cal":len(a),"challenge":len(b)})
    preds=[];models={}
    for regime in ("day","night"):
        tr=supported(a[a.split.eq("train")],regime);ca=supported(a[a.split.eq("cal")],regime);te=supported(b,regime,True)
        p=pair_rows(te,actual=True)
        vs=pair_variants(p,te)
        principal=vs["within_10min_different_satellite_pixel"]
        rr=dict(status="blocked_train_cal_support",train=counts(tr),cal=counts(ca),challenge=counts(te),
            actual_pair_support={k:group_counts(v) for k,v in vs.items()},
            passes_principal_pair_gate=eligible(principal))
        report["regimes"][regime]=rr
        if len(p):p.to_csv(out/f"{regime}_support_pairs.csv.gz",index=False)
        if not enough(tr,30) or not enough(ca,15):continue
        if not eligible(principal):
            rr["status"]="blocked_actual_distinct_pixel_pair_support";continue
        sets=sets_for(regime);models[regime]={}
        for name,fs in sets.items():
            m,cal=fit_fixed(tr,ca,fs)
            te["p_"+name]=predict(m,cal,fs,te)
            models[regime][name]=dict(model=m,calibrator=cal,features=fs)
        names=["p_"+x for x in sets]
        p=pair_rows(te,names,actual=True);vs=pair_variants(p,te)
        rr.update(status="independent_paired_ranking_evaluation",contrasts={})
        for k,v in vs.items():
            q=summarize(v,names)
            if regime=="day":
                q["reflectance_increment_beyond_thermal"]=incremental_pair_summary(v,"p_era5_thermal","p_era5_thermal_reflectance")
            q["passes_pair_gate"]=eligible(v)
            rr["contrasts"][k]=q
        p.to_csv(out/f"{regime}_rank_pairs.csv.gz",index=False)
        te["challenge_regime"]=regime;preds.append(te)
    if preds:
        pd.concat(preds,ignore_index=True).to_csv(out/"challenge_predictions_for_ranking_only.csv.gz",index=False)
        joblib.dump(dict(scope="Frozen 2024 station train/cal recipe; 2021 challenge for ranking only",models=models),out/"frozen_2024_models.joblib")
    report["warning"]="Selected discordant cell-times, not representative station prevalence. No Brier, log loss, marginal AUC, recalibration or annual frequency. Actual distinct GOES pixels are ground-projected; parallax, unresolved fog depth and same-pixel interactions remain. Day/block intervals separate. 2km evidence cannot establish 90m atmospheric skill."
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("train","challenge","sat-train","sat-challenge","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.train,a.challenge,a.sat_train,a.sat_challenge,a.out)
