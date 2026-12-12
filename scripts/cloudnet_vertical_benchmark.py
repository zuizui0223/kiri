"""Calibrate observed supported-window liquid fractions, not surface visibility.
Equal-weight site/time/height windows; paired comparison across held-out sites.
No pixel-independence intervals. Small panel is exploratory.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
MODELS={"thermo":["temperature_K","rh_water"],"thermo_cover":["temperature_K","rh_water","cloud_fraction"],
        "thermo_phase":["temperature_K","rh_water","lwc_g_m3","iwc_g_m3"],
        "full":["temperature_K","rh_water","cloud_fraction","lwc_g_m3","iwc_g_m3"]}
def fit(d,f,y):
    x=d[f].to_numpy();r=d[y].to_numpy()
    return make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000)).fit(
        np.vstack([x,x]),np.r_[np.ones(len(x)),np.zeros(len(x))],logisticregression__sample_weight=np.r_[r,1-r])
def score(y,p,prev):
    y=np.asarray(y);p=np.clip(p,1e-8,1-1e-8)
    if not len(y):return {"n":0}
    # Expected Brier over actual binary samples within each window.
    bs=np.mean(y*(1-p)**2+(1-y)*p**2)
    b0=np.mean(y*(1-prev)**2+(1-y)*prev**2)
    return dict(n=len(y),observed_fraction=float(y.mean()),mean_probability=float(p.mean()),brier=float(bs),
        brier_skill=float(1-bs/b0) if b0>0 else None,log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))))
def run(csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(csv);report={"status":"exploratory_heldout_cloudnet_site_benchmark","sensitivity":{}}
    predictions=[]
    for case,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        d=data[data.model_support.eq(True)&(data[n]>=.5*data.time_samples)].copy()
        d["fraction"]=d[k]/d[n]
        d["lwc_g_m3"]=np.log1p(d.lwc_g_m3.clip(lower=0)*100)
        d["iwc_g_m3"]=np.log1p(d.iwc_g_m3.clip(lower=0)*100)
        parts={s:d[d.split==s].copy() for s in ("train","cal","test")}
        support={s:dict(rows=len(g),sites=int(g.site.nunique()),days=int(g.day.nunique()),positive_windows=int((g.fraction>0).sum()),negative_windows=int((g.fraction<1).sum())) for s,g in parts.items()}
        r={"status":"blocked_insufficient_phase_reference","support":support};report["sensitivity"][case]=r
        if not all(len(g)>=50 and (g.fraction>0).sum()>=10 and (g.fraction<1).sum()>=10 and g.day.nunique()>=3 for g in parts.values()):continue
        tr,ca,te=(parts[x] for x in ("train","cal","test"))
        prev=float(tr.fraction.mean());r.update(status="exploratory_supported_window_phase_probability",models={},training_prevalence=prev)
        for name,f in MODELS.items():
            m=fit(tr,f,"fraction")
            def raw(g):return logit(np.clip(m.predict_proba(g[f].to_numpy())[:,1],1e-6,1-1e-6))
            ca1=ca.assign(raw_score=raw(ca));cal=fit(ca1,["raw_score"],"fraction")
            te1=te.assign(raw_score=raw(te));p=cal.predict_proba(te1[["raw_score"]].to_numpy())[:,1]
            te["p_"+name]=p
            r["models"][name]={"all":score(te.fraction,p,prev),
                 "by_site":{s:score(g.fraction,g["p_"+name],prev) for s,g in te.groupby("site")}}
        te["reference_case"]=case;predictions.append(te)
    if predictions:pd.concat(predictions).to_csv(out/"heldout_predictions.csv.gz",index=False)
    report["warning"]="Cloudnet support-conditioned point-column liquid fraction, not surface fog, global or fine-grid calibration. Site and time dependence; small number of sites. Retrieval uses model-assisted classification."
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("csv");p.add_argument("--out",required=True);a=p.parse_args();run(a.csv,a.out)
