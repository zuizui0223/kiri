"""Fixed site and time holdouts in a new 2023 vertical reference panel.
Fit only train sites on nonheldout dates; calibrate on cal sites on nonheldout dates.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from scripts.cloudnet_vertical_benchmark import fit,score,MODELS
import joblib
def counts(d):
    return dict(rows=len(d),sites=int(d.site.nunique()),days=int(d.day.nunique()),
        positive_windows=int((d.fraction>0).sum()),positive_sites=int(d.loc[d.fraction>0,"site"].nunique()),
        positive_days=int(d.loc[d.fraction>0,"day"].nunique()),negative_windows=int((d.fraction<1).sum()))
def enough(d,min_sites):
    c=counts(d)
    return c["rows"]>=50 and c["positive_windows"]>=10 and c["negative_windows"]>=10 and c["positive_days"]>=3 and c["positive_sites"]>=min_sites
def paired(d,a,b,cluster):
    y=d.fraction.to_numpy();p=d[a].to_numpy();q=d[b].to_numpy()
    delta=y*((1-p)**2-(1-q)**2)+(1-y)*(p*p-q*q)
    ids=[np.flatnonzero(d[cluster].to_numpy()==k) for k in d[cluster].unique()]
    if len(ids)<4:return None
    rng=np.random.default_rng(18);v=[float(delta[np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))])].mean()) for _ in range(1000)]
    return dict(improvement=float(delta.mean()),clusters=len(ids),bootstrap_95=np.quantile(v,[.025,.975]).tolist())
def run(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("pairs.csv.gz"))
    if len(paths)!=4:raise ValueError("four model shards required")
    data=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    if data.duplicated(["site","slot","requested_agl_m"]).any():raise ValueError("duplicate pairs")
    report=dict(status="new_2023_site_date_vertical_benchmark",rows=len(data),old18_supported=int(data.old18_support.sum()),new36_supported=int(data.model_support.sum()),sensitivity={})
    predictions=[];models={}
    for case,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        d=data[data.model_support.eq(True)&(data[n]>=.5*data.time_samples)].copy()
        d["fraction"]=d[k]/d[n]
        for x in ("lwc_g_m3","iwc_g_m3"):d[x]=np.log1p(d[x].clip(lower=0)*100)
        tr=d[(d.split=="train")&~d.heldout_date].copy();ca=d[(d.split=="cal")&~d.heldout_date].copy()
        te=d[d.split=="test"].copy();strict_test=te[te.heldout_date]
        r=dict(status="blocked_insufficient_phase_support",support={name:counts(x) for name,x in [("train",tr),("cal",ca),("test_new_sites",te),("test_new_sites_dates",strict_test)]})
        report["sensitivity"][case]=r
        if not enough(tr,2) or not enough(ca,2) or not enough(te,2):continue
        if set(tr.site)&set(ca.site) or set(tr.site)&set(te.site) or set(ca.site)&set(te.site):raise ValueError("site leakage")
        if set(pd.concat([tr,ca]).day)&set(strict_test.day):raise ValueError("date leakage")
        prev=float(tr.fraction.mean());r.update(status="exploratory_external_site_date_calibration",training_prevalence=prev,models={})
        models[case]={}
        for name,f in MODELS.items():
            m=fit(tr,f,"fraction")
            def raw(q):return logit(np.clip(m.predict_proba(q[f].to_numpy())[:,1],1e-6,1-1e-6))
            cal=fit(ca.assign(raw_score=raw(ca)),["raw_score"],"fraction")
            p=cal.predict_proba(raw(te).reshape(-1,1))[:,1];te["p_"+name]=p
            groups={"all_new_sites":te,"new_sites_and_dates":te[te.heldout_date]}
            groups.update({f"site_{s}":v for s,v in te.groupby("site")})
            r["models"][name]={g:score(v.fraction,v["p_"+name],prev) for g,v in groups.items()}
            models[case][name]=dict(model=m,calibrator=cal,features=f)
        r["paired_comparisons"]={}
        for label,g in [("all_new_sites",te),("new_sites_and_dates",te[te.heldout_date])]:
            if len(g):
                r["paired_comparisons"][label]={a+"__"+b:{c:paired(g,"p_"+a,"p_"+b,c) for c in ("site","day")} for a,b in [("thermo","thermo_phase"),("thermo_cover","full")]}
        te["reference_case"]=case;predictions.append(te)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"heldout_predictions.csv.gz",index=False)
        joblib.dump(dict(scope="Cloudnet supported gate fractions only; no surface or worldwide deployment",models=models),out/"phase_models_exploratory.joblib")
    report["warning"]="Conditioned on supported lidar/radar gates. Model-assisted retrieval, local point vs coarse cell, site/date bootstrap separate, not a globally calibrated fog field."
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
