"""Weather-only baseline: independent dates and geographical blocks.
This is not a satellite/fog-obscuration retrieval; model cloud cover is a proxy.
No model is released if labelled support is inadequate.
"""
import argparse,hashlib,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss,average_precision_score,roc_auc_score,log_loss
import joblib

FEATURES={
 "near_surface":["dewpoint_depression_K","t2m","wind_speed_ms","surface_z"],
 "cloud_layers":["dewpoint_depression_K","t2m","wind_speed_ms","surface_z","low_cover",
                 "mid_cover","high_cover","low_base_agl_m","low_top_agl_m"]}
def block_holdout(lon,lat):
    key=f"{int(np.floor(lon/2))}:{int(np.floor(lat/2))}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%4==0

def counts(x):
    return dict(n=int(len(x)),fog=int((x.fog==1).sum()),nonfog=int((x.fog==0).sum()),
                stations=int(x.station.nunique()),dates=int(x.day.nunique()))
def enough(x,n=5):
    c=counts(x);return min(c["fog"],c["nonfog"])>=n and c["dates"]>=2
def raw(model,x,f):
    return logit(np.clip(model.predict_proba(x[f])[:,1],1e-6,1-1e-6)).reshape(-1,1)
def metrics(y,p,baseline):
    y=np.asarray(y);p=np.asarray(p)
    if not len(y):return {"n":0}
    bs=float(brier_score_loss(y,p));b0=float(brier_score_loss(y,np.repeat(baseline,len(y))))
    out=dict(n=len(y),fog=int(y.sum()),prevalence=float(y.mean()),mean_probability=float(p.mean()),
             brier=bs,brier_skill=(1-bs/b0 if b0>0 else None),log_loss=float(log_loss(y,p,labels=[0,1])))
    if len(np.unique(y))==2:
        out.update(roc_auc=float(roc_auc_score(y,p)),average_precision=float(average_precision_score(y,p)))
    return out
def main():
    a=argparse.ArgumentParser();a.add_argument("csv");a.add_argument("--out",required=True)
    q=a.parse_args();out=pathlib.Path(q.out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(q.csv);d=d[d.fog.isin([0,1])].copy()
    d["low_base_agl_m"]=d.low_base_msl_m-d.surface_z
    d["low_top_agl_m"]=d.low_top_msl_m-d.surface_z
    d["heldout_block"]=[block_holdout(x,y) for x,y in zip(d.lon,d.lat)]
    assert d.groupby("day").split.nunique().max()==1
    roles={"train":d[(d.split=="train")&~d.heldout_block].copy(),
           "cal":d[(d.split=="cal")&~d.heldout_block].copy(),
           "test":d[d.split=="test"].copy(),
           "test_unseen_block":d[(d.split=="test")&d.heldout_block].copy()}
    report={"status":"blocked_insufficient_label_support","roles":{k:counts(v) for k,v in roles.items()},
            "upper_cover_regimes_are_model_proxies":True,"mountain_transfer_unvalidated":True}
    def save():
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if not all(enough(roles[k]) for k in ("train","cal","test")):
        save();return
    tr,ca,te=roles["train"],roles["cal"],roles["test"]
    prevalence=float(tr.fog.mean());report["status"]="exploratory_weather_only_baseline";report["models"]={}
    report["train_prevalence"]=prevalence
    bins=[];models={}
    for name,f in FEATURES.items():
        # Two fixed baselines with a common learner; no selection on test.
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=25,
                    l2_regularization=5,early_stopping=False,random_state=12)
        model.fit(tr[f],tr.fog)
        cal=LogisticRegression(C=1.0).fit(raw(model,ca,f),ca.fog)
        p=cal.predict_proba(raw(model,te,f))[:,1]
        te["p_"+name]=p
        groups={"all_test_dates":np.ones(len(te),bool),"unseen_date_and_block":te.heldout_block.to_numpy(),
                "large_model_upper_cover":te.upper_cover_regime.eq("large_model_upper_cover").to_numpy(),
                "small_model_upper_cover":te.upper_cover_regime.eq("small_model_upper_cover").to_numpy(),
                "unresolved_model_upper_cover":te.upper_cover_regime.eq("unresolved").to_numpy()}
        report["models"][name]={g:metrics(te.fog.to_numpy()[m],p[m],prevalence) for g,m in groups.items()}
        for g,m in groups.items():
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                keep=m&(p>=lo)&((p<hi) if hi<1 else (p<=hi))
                if keep.any():bins.append(dict(model=name,group=g,lo=lo,hi=hi,n=int(keep.sum()),
                    mean_p=float(p[keep].mean()),observed=float(te.fog.to_numpy()[keep].mean())))
        models[name]={"model":model,"calibrator":cal,"features":f}
    te.to_csv(out/"heldout_predictions.csv",index=False)
    pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
    # Prevent an airport-only exploratory classifier from being silently used as a mountain product.
    joblib.dump({"models":models,"scope":"airport_weather_only_exploratory_not_mountain",
                 "upper_cover_proxy_not_observed_obscuration":True},out/"airport_baselines.joblib")
    save()
if __name__=="__main__":main()
