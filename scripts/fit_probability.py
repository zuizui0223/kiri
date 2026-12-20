"""Fit a direct surface-fog model on independently labelled collocations.
CSV columns: split (train/cal/test), region, event_id, fog (0/1), feature columns.
Region and weather event must be disjoint across splits. For operational use
freeze split before inspecting outcomes; report per-elevation/day-night metrics.
"""
import argparse, json, pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, average_precision_score, log_loss

def main():
    p=argparse.ArgumentParser()
    p.add_argument("csv");p.add_argument("out");p.add_argument("--features",required=True)
    a=p.parse_args()
    d=pd.read_csv(a.csv); f=a.features.split(",")
    if set(f)&{"fog","split","region","event_id","visibility_m","weather_code","label_source"}:
        raise ValueError("label/leakage columns cannot be predictors")
    if len(f)!=len(set(f)):raise ValueError("duplicate feature")
    if d[["split","region","event_id","fog"]].isna().any().any():
        raise ValueError("unknown labels/split groups must not enter training")
    if set(d.fog.unique())!={0,1} or set(d.split.unique())!={"train","cal","test"}:
        raise ValueError("binary labels and three splits required")
    for group in ("region","event_id"):
        if d.groupby(group).split.nunique().max()>1:raise ValueError(f"leakage across {group}")
    parts={s:d[d.split==s].copy() for s in ("train","cal","test")}
    if any(g.fog.nunique()!=2 for g in parts.values()):raise ValueError("each split needs both classes")
    model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,
            min_samples_leaf=30,l2_regularization=2,early_stopping=False,random_state=20261212)
    model.fit(parts["train"][f],parts["train"].fog)
    def raw(g): return logit(np.clip(model.predict_proba(g[f])[:,1],1e-6,1-1e-6)).reshape(-1,1)
    cal=LogisticRegression(C=1.0).fit(raw(parts["cal"]),parts["cal"].fog)
    test=parts["test"]; pr=cal.predict_proba(raw(test))[:,1]; y=test.fog
    baseline=np.repeat(parts["train"].fog.mean(),len(y))
    bs=brier_score_loss(y,pr); b0=brier_score_loss(y,baseline)
    reliability=[]
    for lo in np.arange(0,1,.1):
        hi=lo+.1; mask=(pr>=lo)&((pr<hi) if hi<.999 else (pr<=1))
        if mask.any(): reliability.append(dict(lo=float(lo),n=int(mask.sum()),
             mean_prediction=float(pr[mask].mean()),observed=float(y.to_numpy()[mask].mean())))
    report=dict(n_train=len(parts["train"]),n_cal=len(parts["cal"]),n_test=len(test),
                brier=float(bs),brier_skill=float(1-bs/b0),roc_auc=float(roc_auc_score(y,pr)),
                average_precision=float(average_precision_score(y,pr)),log_loss=float(log_loss(y,pr)),
                test_prevalence=float(y.mean()),reliability=reliability,
                status="held_out_station_validation_not_fine_grid_validation")
    out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    test.assign(p_fog=pr).to_csv(out/"test_predictions.csv",index=False)
    joblib.dump({"model":model,"calibrator":cal,"features":f},out/"model.joblib")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
