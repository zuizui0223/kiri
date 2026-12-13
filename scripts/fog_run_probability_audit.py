"""V0.52: diagnostic temporal baselines and joint observed-run probabilities.

Use exact V0.51 heldout predictions; no fitting to heldout labels. Windows
consume the sequence of lagged observed weather at each step, so k>1 is
retrospective joint-state evaluation, NOT a forecast k hours in advance.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_run_probability import coupling_strength,conditional_coupling,smooth,window_probability,observed_windows
from kiri.fog_transition import propagate
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.probability_diagnostics import calibration_diagnostics
from kiri.transfer_decomposition import auc_parts
KEYS=["STATION","slot"]
MODELS=("baseline","smoothed","recursive")
RUN_MODELS=("independent_baseline","independent_recursive","fixed_coupling_baseline","fixed_coupling_recursive","dynamic_markov")

def train_reference(summary,k):
    a=summary["transition_fit_roles"]["0"]["train"]
    b=summary["transition_fit_roles"]["1"]["train"]
    n=a["n"]+b["n"]
    if n!=summary["train"]["n"] or a["fog"]+b["fog"]!=summary["train"]["fog"]:raise ValueError("training count mismatch")
    pi=float(summary["training_prevalence"])
    p11=b["fog"]/b["n"]
    # A fixed Markov reference constructed from training counts only.
    # Not a measured training k-hour run frequency.
    return pi*p11**(k-1)

def evaluate(q,models,reference):
    r={"counts":counts(q),"passes_label_gate":enough(q,30),"models":{},"paired":{}}
    if not r["passes_label_gate"]:return r
    for m in models:
        r["models"][m]=dict(metrics=metrics(q.fog,q[m],reference),
             calibration=calibration_diagnostics(q.fog,q[m]),station_auc=auc_parts(q,m,"STATION"))
    if models==MODELS:
        comparisons=[("baseline","smoothed"),("baseline","recursive"),("smoothed","recursive")]
    else:
        comparisons=[("independent_baseline","dynamic_markov"),("independent_recursive","dynamic_markov"),
                     ("fixed_coupling_baseline","dynamic_markov"),("fixed_coupling_recursive","dynamic_markov")]
    for a,b in comparisons:
        r["paired"][a+"__"+b]={g:paired_delta(q,a,b,g) for g in ("day","STATION","block")}
    return r

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=json.loads((root/"summary.json").read_text())
    if s["status"]!="evaluated_reused_2021_block_week_holdout":raise ValueError("wrong parent")
    d=pd.read_csv(root/"test_predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if len(d)!=s["test_feature_rows"] or len(d)!=46934 or d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2021).all():raise ValueError("wrong test table")
    if not d.fog.dropna().isin([0,1]).all():raise ValueError("wrong labels")
    for f in ("baseline","q01","q11","recursive"):
        if not d[f].between(0,1).all():raise ValueError("invalid probability "+f)
    a=s["transition_fit_roles"]["0"]["train"];b=s["transition_fit_roles"]["1"]["train"]
    strength=coupling_strength(a["n"]+b["n"],b["n"],a["fog"]+b["fog"],b["fog"])
    point=[];windows={k:[] for k in (2,3,6)};max_replay=0.
    for _,v in d.sort_values(KEYS).groupby("STATION",sort=False):
        q=v.copy()
        link=q.slot.diff().eq(pd.Timedelta(hours=1)).to_numpy()
        p,age=propagate(q.q01,q.q11,q.baseline,link)
        max_replay=max(max_replay,float(np.max(abs(p-q.recursive.to_numpy()))))
        if not np.array_equal(age,q.hours_since_reset.to_numpy()):raise ValueError("reset replay")
        q["smoothed"]=smooth(q.baseline,link,strength)
        point.append(q)
        b0=q.baseline.to_numpy();b1=q.recursive.to_numpy()
        # Use same one-time marginals when comparing independent / fixed /
        # weather-dependent dependence. Constant coupling is fitted to
        # TRAIN transition counts, not to the heldout sequence.
        c0=np.r_[0.,conditional_coupling(b0[:-1],b0[1:],strength)]
        c1=np.r_[0.,conditional_coupling(b1[:-1],b1[1:],strength)]
        for k in windows:
            w=q[KEYS+["block","day","hours_since_reset"]].copy()
            w["fog"]=observed_windows(q.fog,link,q.known_transition.eq(True),k)
            w["independent_baseline"]=window_probability(b0,b0,link,k)
            w["independent_recursive"]=window_probability(b1,b1,link,k)
            w["fixed_coupling_baseline"]=window_probability(b0,c0,link,k)
            w["fixed_coupling_recursive"]=window_probability(b1,c1,link,k)
            w["dynamic_markov"]=window_probability(b1,q.q11,link,k)
            windows[k].append(w)
    if max_replay>1e-10:raise ValueError("recursive probability replay mismatch")
    q=pd.concat(point,ignore_index=True)
    q=q[q.fog.isin([0,1])].copy()
    report=dict(status="archived_transition_joint_run_diagnostic",parent_run=49045713140,
        fixed_training_coupling_strength=strength,training_persistence=b["fog"]/b["n"],
        recursive_replay_max_abs=max_replay,point={},windows={})
    prev=float(s["training_prevalence"])
    for name,z in [("all",q),("after_ge6_steps",q[q.hours_since_reset.ge(6)])]:
        report["point"][name]=evaluate(z,MODELS,prev)
    tables=[]
    for k,parts in windows.items():
        x=pd.concat(parts,ignore_index=True)
        observed=x.fog.isin([0,1])
        valid=x[list(RUN_MODELS)].notna().all(axis=1)
        if (observed&~valid).any():raise ValueError("known window lacks probability")
        z=x[observed&valid].copy()
        for m in RUN_MODELS:
            if not z[m].between(0,1).all():raise ValueError("invalid joint score")
        ref=train_reference(s,k)
        r=evaluate(z,RUN_MODELS,ref)
        r.update(candidate_start_rows=len(x),weather_contiguous_windows=int(valid.sum()),
                 known_window_fraction=float(len(z)/int(valid.sum())) if valid.any() else None,
                 fixed_markov_training_reference=ref)
        report["windows"][str(k)]=r
        tables.append(z.assign(window_reports=k))
    q[KEYS+["fog","baseline","smoothed","recursive","hours_since_reset"]].to_csv(out/"point_predictions.csv.gz",index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/"window_predictions.csv.gz",index=False)
    report["warning"]="Reused V0.51 heldout predictions and previously inspected 2021 observations, no fresh independent confirmation. K positive reports at consecutive nominal hourly slots, not uninterrupted physical fog or onset-specific event duration. Multi-hour windows use weather predictors available sequentially, including weather measured after the window starts; retrospective joint probability, NOT k-hour-ahead forecast. All models evaluated on identical known windows; overlapping windows and separate cluster bootstrap sensitivities not independent. Fixed coupling and smoother strength from training transition counts, not optimized to test; fixed Markov reference is constructed, not actual training run frequency. Marginal-preserving fixed coupling versus dynamic Markov isolates a dependence benchmark with same recursive marginals, not causal mechanism. No annual exposure or global map release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for group,r in [*report["point"].items(),*((f"window_{k}",r) for k,r in report["windows"].items())]:
        compact[group]={"counts":r["counts"],"gate":r["passes_label_gate"],"models":{m:v["metrics"] for m,v in r["models"].items()},"paired":r["paired"]}
    print(json.dumps(dict(status=report["status"],strength=strength,recursive_replay=max_replay,groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
