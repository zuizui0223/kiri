"""Reuse V0.18 data; no new external validation or model deployment.
Test the cloud-fraction ceiling hypothesis, and quantify reference missingness."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from scripts.cloudnet_vertical_benchmark import fit,score
from scripts.cloudnet_external_benchmark import enough,counts,paired
from kiri.phase_probability import fraction_bounds,brier_bounds,gated_fit,gated_eta,gated_calibrate,gated_predict
def read(root,name):
    p=sorted(pathlib.Path(root).rglob(name))
    if len(p)!=4:raise ValueError("expected four pinned shards")
    d=pd.concat([pd.read_csv(x) for x in p],ignore_index=True)
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["site","slot","requested_agl_m"]).any():raise ValueError("duplicate rows")
    return d
def run(refroot,pairroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ref=read(refroot,"vertical_reference.csv.gz");data=read(pairroot,"pairs.csv.gz")
    key=["site","slot","requested_agl_m"]
    r=data.merge(ref[key+["valid","positive","strict_valid","strict_positive","time_samples","categorize_uuid"]],on=key,how="left",validate="one_to_one",suffixes=("","_ref"),indicator=True)
    if not r["_merge"].eq("both").all():raise ValueError("unmatched reference keys")
    for k in ("valid","positive","strict_valid","strict_positive","time_samples","categorize_uuid"):
        if not (r[k]==r[k+"_ref"]).all():raise ValueError("reference mismatch "+k)
    report=dict(status="exploratory_structural_and_support_diagnostic_reused_panel",reference_rows=len(ref),pair_rows=len(data),cases={})
    preds=[]
    for case,n,k in [("primary","valid","positive"),("strict","strict_valid","strict_positive")]:
        a=ref[ref.gate_supported.eq(True)&(ref.time_samples>0)].copy()
        lo,hi=fraction_bounds(a.time_samples,a[k],a[n]);a["lo"]=lo;a["hi"]=hi
        d=data[data.model_support.eq(True)&(data[n]>=.5*data.time_samples)].copy()
        d["fraction"]=d[k]/d[n];d["lo"],d["hi"]=fraction_bounds(d.time_samples,d[k],d[n])
        for x in ("lwc_g_m3","iwc_g_m3"):d["log_"+x]=np.log1p(d[x].clip(lower=0)*100)
        d["logit_cover"]=logit(np.clip(d.cloud_fraction,1e-6,1-1e-6))
        tr=d[(d.split=="train")&~d.heldout_date].copy();ca=d[(d.split=="cal")&~d.heldout_date].copy();te=d[d.split=="test"].copy()
        rr=dict(status="blocked",support={name:counts(v) for name,v in [("train",tr),("cal",ca),("test",te),("test_new_dates",te[te.heldout_date])]},
            all_reference_missingness={name:dict(windows=len(v),mean_known_share=float((v[n]/v.time_samples).mean()),mean_lower=float(v.lo.mean()),mean_upper=float(v.hi.mean())) for name,v in a.groupby("split")})
        report["cases"][case]=rr
        if not all(enough(v,2) for v in (tr,ca,te)):continue
        prev=float(tr.fraction.mean())
        rr.update(status="exploratory_paired_comparison",training_prevalence=prev,metrics={},ceiling_audit={})
        te["p_raw_cover"]=te.cloud_fraction
        # Direct raw fraction, calibrated cover-only and unrestricted thermodynamics+cover.
        sets={"cover_only":["logit_cover"],"thermo_cover":["temperature_K","rh_water","cloud_fraction"],
              "full":["temperature_K","rh_water","cloud_fraction","log_lwc_g_m3","log_iwc_g_m3"]}
        for name,f in sets.items():
            m=fit(tr,f,"fraction")
            def raw(g):return logit(np.clip(m.predict_proba(g[f].to_numpy())[:,1],1e-6,1-1e-6))
            cal=fit(ca.assign(raw_score=raw(ca)),["raw_score"],"fraction")
            te["p_"+name]=cal.predict_proba(raw(te).reshape(-1,1))[:,1]
        for name,f in [("gated_thermo",["temperature_K","rh_water"]),("gated_phase",["temperature_K","rh_water","log_lwc_g_m3","log_iwc_g_m3"])]:
            m=gated_fit(tr[f],tr.cloud_fraction,tr.fraction)
            cal=gated_calibrate(gated_eta(m,ca[f]),ca.cloud_fraction.to_numpy(),ca.fraction.to_numpy())
            te["p_"+name]=gated_predict(m,cal,te[f],te.cloud_fraction)
        names=["raw_cover","cover_only","thermo_cover","full","gated_thermo","gated_phase"]
        for g,v in [("all_new_sites",te),("new_sites_dates",te[te.heldout_date])]:
            if not len(v):continue
            rr["ceiling_audit"][g]=dict(n=len(v),conditional_fraction_above_cover=float((v.fraction>v.cloud_fraction).mean()),
                all_sample_lower_above_cover=float((v.lo>v.cloud_fraction).mean()),mean_missing_share=float(1-(v[n]/v.time_samples).mean()))
            rr["metrics"][g]={m:{**score(v.fraction,v["p_"+m],prev),"all_recorded_sample_brier_bounds":brier_bounds(v["p_"+m],v.lo,v.hi)} for m in names}
        te["reference_case"]=case;preds.append(te)
    if preds:pd.concat(preds).to_csv(out/"heldout_predictions.csv.gz",index=False)
    report["note"]="Conditional supported-gate targets differ from coarse volume cloud fraction. Bounds assume only unknown labels may vary, not instrument error. Gating is a testable structural hypothesis, not a physical constraint on point observations. Reused panel."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--references",required=True);p.add_argument("--pairs",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.references,a.pairs,a.out)
