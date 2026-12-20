"""Freeze 2024 V0.26 models without requiring external test success.

Identical support/features/learner/calibration as V0.30, no heldout outcomes
inspected or used. Models are provisional station predictors, not fog maps.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib,sklearn,scipy
from scripts.external_profile_benchmark import counts,enough
from scripts.satellite_station_panel import heldout

def run(train,satellite,out):
    # Optional geospatial/I/O dependencies only needed for actual benchmark.
    from scripts.satellite_increment import merge_pairs,WEATHER,T,D
    from scripts.dense_spectral_challenge import supported,sets_for,fit_fixed,predict
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=merge_pairs(train,satellite)
    if not d.slot.dt.year.eq(2024).all() or d.block.map(heldout).any() or not d.split.isin(["train","cal"]).all():raise ValueError("wrong 2024 fit panel")
    if d.groupby("day").split.nunique().max()>1 or d.duplicated(["STATION","slot"]).any():raise ValueError("leakage")
    for f in set(WEATHER+T+D):d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    report=dict(status="frozen_2024_fit_cal_only_not_external_skill",source_run=48977007071,
         source_rows=len(d),matched_satellite_rows=int(d.fog_sat.notna().sum()),regimes={},
         versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__))
    bundle={};rows=[]
    for regime in ("day","night"):
        tr=supported(d[d.split.eq("train")],regime)
        ca=supported(d[d.split.eq("cal")],regime)
        rr=dict(status="blocked_fit_cal_support",train=counts(tr),cal=counts(ca))
        report["regimes"][regime]=rr
        if not enough(tr,30) or not enough(ca,15):continue
        rr.update(status="fit_cal_frozen",training_prevalence=float(tr.fog.mean()),features={})
        bundle[regime]={}
        for name,fs in sets_for(regime).items():
            m,cal=fit_fixed(tr,ca,fs)
            obj=dict(model=m,calibrator=cal,features=fs)
            bundle[regime][name]=obj
            ca["p_"+name]=predict(m,cal,fs,ca)
            rr["features"][name]=fs
        ca["fit_regime"]=regime;rows.append(ca)
    if bundle:
        joblib.dump(dict(scope="2024 training and calibration only; external validation required",
            source_run=48977007071,versions=report["versions"],models=bundle),out/"frozen_probability_models.joblib")
        pd.concat(rows,ignore_index=True).to_csv(out/"calibration_replay_not_external.csv.gz",index=False)
    report["warning"]="Calibration predictions are in-sample with respect to calibrator. Do not report external accuracy or release the models. No 2020/2021/2022 labels read."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--satellite",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.train,a.satellite,a.out)
