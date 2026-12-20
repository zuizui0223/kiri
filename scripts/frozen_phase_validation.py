"""V0.21: fit only original V0.18 training/calibration rows.
Evaluate V0.19 candidates without alteration on 2022 data.
No selection of model, site or date using new reference outcomes.
"""
import argparse,json,pathlib,hashlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from scripts.phase_support_benchmark import read
from scripts.cloudnet_external_benchmark import enough,counts,paired
from scripts.cloudnet_vertical_benchmark import fit,score
from kiri.phase_probability import fraction_bounds,brier_bounds,gated_fit,gated_eta,gated_calibrate,gated_predict
SETS={"cover_only":["logit_cover"],"thermo_cover":["temperature_K","rh_water","cloud_fraction"],
      "full":["temperature_K","rh_water","cloud_fraction","log_lwc_g_m3","log_iwc_g_m3"]}
GATED={"gated_thermo":["temperature_K","rh_water"],
       "gated_phase":["temperature_K","rh_water","log_lwc_g_m3","log_iwc_g_m3"]}
def verify(ref,pairs):
    key=["site","slot","requested_agl_m"]
    cols=["valid","positive","strict_valid","strict_positive","time_samples","categorize_uuid"]
    d=pairs.merge(ref[key+cols],on=key,how="left",validate="one_to_one",indicator=True,suffixes=("","_ref"))
    if not d._merge.eq("both").all():raise ValueError("unmatched reference")
    for k in cols:
        if not (d[k]==d[k+"_ref"]).all():raise ValueError("reference mismatch "+k)
def prep(data,n,k):
    d=data[data.model_support.eq(True)&(data[n]>=.5*data.time_samples)].copy()
    d["fraction"]=d[k]/d[n];d["lo"],d["hi"]=fraction_bounds(d.time_samples,d[k],d[n])
    for x in ("lwc_g_m3","iwc_g_m3"):d["log_"+x]=np.log1p(d[x].clip(lower=0)*100)
    d["logit_cover"]=logit(np.clip(d.cloud_fraction,1e-6,1-1e-6))
    return d
def run(oldroot,newroot,newrefs,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    old=read(oldroot,"pairs.csv.gz");new=read(newroot,"pairs.csv.gz");ref=read(newrefs,"vertical_reference.csv.gz");verify(ref,new)
    if not old.slot.dt.year.eq(2023).all() or not new.slot.dt.year.eq(2022).all():raise ValueError("wrong year")
    if set(old.categorize_uuid)&set(new.categorize_uuid):raise ValueError("source overlap")
    fit_sites=set(old[old.split.isin(["train","cal"])].site)
    if set(new.site)&fit_sites:raise ValueError("training/calibration site overlap")
    oldsites=set(old.site)
    report=dict(status="frozen_cross_year_cloudnet_validation_not_global_release",source_rows=len(old),reference_rows=len(ref),pair_rows=len(new),model_supported=int(new.model_support.sum()),cases={})
    models={};predictions=[]
    for case,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        d=prep(old,n,k);te=prep(new,n,k)
        tr=d[(d.split=="train")&~d.heldout_date].copy();ca=d[(d.split=="cal")&~d.heldout_date].copy()
        rr=dict(status="blocked_insufficient_support",support={s:counts(g) for s,g in [("train",tr),("cal",ca),("test",te),("entirely_new_sites",te[~te.site.isin(oldsites)])]})
        report["cases"][case]=rr
        if not all(enough(v,2) for v in (tr,ca,te)):continue
        prev=float(tr.fraction.mean());rr.update(status="frozen_external_evaluation",training_prevalence=prev,metrics={},comparisons={})
        models[case]={}
        te["p_raw_cover"]=te.cloud_fraction
        for name,f in SETS.items():
            m=fit(tr,f,"fraction")
            def raw(q):return logit(np.clip(m.predict_proba(q[f].to_numpy())[:,1],1e-6,1-1e-6))
            cal=fit(ca.assign(raw_score=raw(ca)),["raw_score"],"fraction")
            te["p_"+name]=cal.predict_proba(raw(te).reshape(-1,1))[:,1]
            models[case][name]=dict(kind="logistic",features=f,model=m,calibrator=cal)
        for name,f in GATED.items():
            m=gated_fit(tr[f],tr.cloud_fraction,tr.fraction)
            cal=gated_calibrate(gated_eta(m,ca[f]),ca.cloud_fraction.to_numpy(),ca.fraction.to_numpy())
            te["p_"+name]=gated_predict(m,cal,te[f],te.cloud_fraction)
            models[case][name]=dict(kind="gated",features=f,model=m,calibrator=cal)
        names=["raw_cover",*SETS,*GATED]
        groups={"all_2022":te,"entirely_new_sites":te[~te.site.isin(oldsites)],"prior_test_sites":te[te.site.isin(oldsites)]}
        groups.update({"site_"+str(s):g for s,g in te.groupby("site")})
        groups.update({"height_150_550":te[te.requested_agl_m<=550],"height_650_1450":te[te.requested_agl_m>=650]})
        for g,v in groups.items():
            if len(v):
                rr["metrics"][g]={m:{**score(v.fraction,v["p_"+m],prev),"all_recorded_sample_brier_bounds":brier_bounds(v["p_"+m],v.lo,v.hi)} for m in names}
        for a,b in [("raw_cover","cover_only"),("cover_only","gated_thermo"),("gated_thermo","gated_phase"),("thermo_cover","full")]:
            rr["comparisons"][a+"__"+b]={c:paired(te,"p_"+a,"p_"+b,c) for c in ("site","day")}
        rr["ceiling_audit"]=dict(conditional_fraction_above_cover=float((te.fraction>te.cloud_fraction).mean()),lower_bound_above_cover=float((te.lo>te.cloud_fraction).mean()))
        te["reference_case"]=case;predictions.append(te)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"external_predictions.csv.gz",index=False)
        joblib.dump(dict(scope="Cloudnet support-conditioned vertical point occurrence; no global or surface deployment",models=models),out/"frozen_candidate_models.joblib")
    report["warning"]="Model-assisted radar/lidar reference, unknowns bounded but no all-weather calibration. Historical independent year/sites, no fit to 2022. Sites may have prior exploratory use; entirely new sites reported separately. No proof of ecological transfer or global release."
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--old",required=True);p.add_argument("--new",required=True);p.add_argument("--references",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.old,a.new,a.references,a.out)
