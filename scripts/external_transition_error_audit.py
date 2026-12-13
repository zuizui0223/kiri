"""V0.56 diagnose the external temporal model's probability error.

Reuse V0.55 only, no new fit, no recalibration, no downloaded weather.
Exact initial-marginal versus conditional-continuation error accounting.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.transition_error_parts import decompose,weighted_summary
from kiri.fog_run_probability import conditional_coupling
from kiri.probability_diagnostics import calibration_diagnostics
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
KEYS=["STATION","slot"]

def read(path,cols=None):
    d=pd.read_csv(path,usecols=cols,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if not d.slot.dt.year.eq(2019).all():raise ValueError("wrong year")
    return d

def conditional_score(q,p,ref):
    r=dict(counts=counts(q),gate=enough(q,30),training_reference=ref)
    if len(q):
        r["observed_fraction"]=float(q.fog.mean());r["mean_prediction"]=float(q[p].mean())
    if r["gate"]:
        r["metrics"]=metrics(q.fog,q[p],ref)
        r["calibration"]=calibration_diagnostics(q.fog,q[p])
        q=q.assign(state_reference=ref)
        r["gain_vs_state_reference"]={k:paired_delta(q,"state_reference",p,k) for k in ("day","STATION","block")}
    return r

def cluster_parts(d,cols):
    """Separate site and date bootstrap on a fixed window population."""
    result={}
    for group in ("day","STATION","block"):
        a=d.groupby(group)[list(cols)].sum().to_numpy(float)
        n=d.groupby(group).size().to_numpy(float)
        if len(n)<5:result[group]=None;continue
        rng=np.random.default_rng(56)
        ii=rng.integers(0,len(n),size=(1000,len(n)))
        val=a[ii].sum(axis=1)/n[ii].sum(axis=1)[:,None]
        result[group]={"clusters":len(n),"intervals":{f:np.quantile(val[:,i],[.025,.975]).tolist() for i,f in enumerate(cols)}}
    return result

def build_window(d,w,k,strength):
    q=w[w.fog.isin([0,1])].copy().reset_index(drop=True)
    x=d[KEYS+["window","fog","recursive","q11","lag1","native_geometry_ok"]].copy()
    # Shift endpoints to the initial key, preserving exact station/time.
    for j in range(k):
        a=x.copy();a.slot-=pd.Timedelta(hours=j)
        a=a.rename(columns={f:f+"_"+str(j) for f in a.columns if f not in KEYS})
        q=q.merge(a,on=KEYS,how="left",validate="one_to_one")
        if not q["window_"+str(j)].eq(q.window).all() or not q["native_geometry_ok_"+str(j)].eq(True).all() or not q["fog_"+str(j)].isin([0,1]).all():
            raise ValueError("known window geometry/label mismatch")
        if j and not q["lag1_"+str(j)].eq(q["fog_"+str(j-1)]).all():raise ValueError("known transition mismatch")
    y=q.fog_0.to_numpy(float);p=q.recursive_0.to_numpy(float)
    r=np.ones(len(q),float);s=r.copy();fixed=r.copy()
    for j in range(1,k):
        r*=q["fog_"+str(j)].to_numpy(float)
        s*=q["q11_"+str(j)].to_numpy(float)
        fixed*=conditional_coupling(q["recursive_"+str(j-1)],q["recursive_"+str(j)],strength)
    if not np.array_equal(y*r,q.fog.to_numpy(float)) or not np.allclose(p*s,q.dynamic,atol=1e-10,rtol=0) or not np.allclose(p*fixed,q.fixed,atol=1e-10,rtol=0):
        raise ValueError("archived joint replay mismatch")
    q["initial_p"]=p;q["initial_y"]=y;q["future_p"]=s;q["future_y"]=r;q["fixed_future_p"]=fixed
    for name,val in decompose(p,s,y,r).items():q[name]=val
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    return q

def window_report(q,ref):
    r=dict(counts=counts(q),gate=enough(q,30))
    if not len(q):return r
    r["error_parts"]=weighted_summary(q.initial_p,q.future_p,q.initial_y,q.future_y)
    parts=("initial_term","continuation_term","initial_symmetric","continuation_symmetric")
    r["error_parts_cluster95"]=cluster_parts(q,parts)
    # Conditional survival skill among ACTUAL observed starts; useful to
    # separate a defective initial marginal from a defective transition.
    z=q[q.initial_y.eq(1)].copy();z["fog"]=z.future_y
    r["conditional_dynamic"]=conditional_score(z,"future_p",ref)
    r["conditional_fixed"]=conditional_score(z,"fixed_future_p",ref)
    if enough(z,30):
        r["dynamic_vs_fixed_conditional"]={g:paired_delta(z,"fixed_future_p","future_p",g) for g in ("day","STATION","block")}
    q=q.copy()
    y=q.fog.to_numpy(float)
    q["dynamic_minus_fixed_loss"]=(q.dynamic-y)**2-(q.fixed-y)**2
    r["dynamic_minus_fixed_brier_parts"]={str(state):float(q.loc[q.fog.eq(state),"dynamic_minus_fixed_loss"].sum()/len(q)) for state in (0,1)}
    return r

def run(parent,training,out):
    parent=pathlib.Path(parent);training=pathlib.Path(training);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=json.loads((parent/"summary.json").read_text());t=json.loads((training/"summary.json").read_text())
    if s["status"]!="frozen_2021_era5_transition_external_2019" or t["status"]!="evaluated_era5_only_reused_2021_calendar":raise ValueError("wrong pinned source")
    strength=float(t["fixed_coupling_strength"]);p11=float(t["training_persistence"])
    refs={str(i):t["transition_fit_roles"][str(i)]["train"]["fog"]/t["transition_fit_roles"][str(i)]["train"]["n"] for i in (0,1)}
    if not np.isclose(refs["1"],p11,atol=1e-12,rtol=0):raise ValueError("reference mismatch")
    d=read(parent/"predictions.csv.gz")
    if len(d)!=s["feature_rows"] or len(d)!=561600 or d.duplicated(KEYS).any() or not d.fog.dropna().isin([0,1]).all():raise ValueError("point parent identity")
    for f in ("baseline","recursive","q01","q11"):
        if not d[f].between(0,1).all():raise ValueError("invalid probability")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    known=d[d.fog.isin([0,1])&d.lag1.isin([0,1])].copy()
    if len(known)!=128701 or int(known.fog.sum())!=818:raise ValueError("wrong conditional denominator")
    report=dict(status="descriptive_external_transition_error_decomposition",source_run=49047898112,training_run=49046478737,
        transition_references=refs,transition_fit_roles=t["transition_fit_roles"],point={},windows={})
    for group,q in [("all",known),*list(known.groupby("elevation_band"))]:
        report["point"][group]={str(state):conditional_score(q[q.lag1.eq(state)],"q0"+str(1) if state==0 else "q11",refs[str(state)]) for state in (0,1)}
    w=read(parent/"window_predictions.csv.gz",["STATION","slot","block","window","ELEVATION","elevation_band","fog","fixed","dynamic","window_reports"])
    if w.duplicated(KEYS+["window_reports"]).any() or set(w.window_reports)!={2,3,6}:raise ValueError("wrong window archive")
    tables=[]
    for k,expected in [(2,(126117,550)),(3,(118538,342)),(6,(100812,94))]:
        q=build_window(d,w[w.window_reports.eq(k)],k,strength)
        if (len(q),int(q.fog.sum()))!=expected:raise ValueError("window denominator changed")
        report["windows"][str(k)]={g:window_report(z,p11**(k-1)) for g,z in [("all",q),*list(q.groupby("elevation_band"))]}
        tables.append(q[KEYS+["window_reports","block","fog","initial_p","initial_y","future_p","future_y","fixed_future_p","initial_term","continuation_term","initial_symmetric","continuation_symmetric"]])
    pd.concat(tables,ignore_index=True).to_csv(out/"joint_error_parts.csv.gz",index=False)
    report["warning"]="Previously inspected frozen 2019 predictions only. Exact signed factor accounting on same known windows, not causal or independent error decomposition. Observed-start oracle uses actual outcome and is not deployable. Conditional continuation is assessed only where first report was fog and all subsequent reports known. Symmetric split is order sensitivity, not causal identification. Overlapping windows and cluster intervals descriptive. No model refit, no changed scores, no annual exposure or fine-grid validation."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={"point":{g:{state:{k:v.get(k) for k in ("counts","gate","observed_fraction","mean_prediction","metrics")} for state,v in x.items()} for g,x in report["point"].items()},"windows":{k:{g:{a:v.get(a) for a in ("counts","gate","error_parts","error_parts_cluster95","conditional_dynamic","conditional_fixed","dynamic_minus_fixed_brier_parts")} for g,v in x.items()} for k,x in report["windows"].items()}}
    print(json.dumps(dict(status=report["status"],**compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","training","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.parent,a.training,a.out)
