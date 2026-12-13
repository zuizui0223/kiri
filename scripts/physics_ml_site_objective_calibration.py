"""V0.26: source-only monotone calibration with different statistical units.

The V0.25 HGB scores remain fixed. Compare per-report log loss, equal-site
log loss and squared site-mean residual on the same 2024 calibration rows.
No new data retrieval or fit to 2017; previously inspected target.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
import joblib,scipy,sklearn,xgboost as xgb
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from scripts.physics_ml_local_weather_substitution import substitute,OBS
from scripts.weather_only_transfer import predict
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
from scripts.physics_ml_exposure_increment import metrics as site_metrics,gain
from scripts.physics_ml_matched_controls import cluster_gain
from scripts.fresh_global_calendar import blocks
from kiri.transfer_decomposition import auc_parts,brier_parts

BASE=[f"{a}_matched_{v}" for a in ("surface","geometry_static") for v in ("native","local_thermo","local_all")]
OBJECTIVES=("row_log","site_log","site_mean")
METHODS=("original",)+OBJECTIVES
PENALTY=.01
BOUNDS=((-4.,4.),(.25,4.))

def margin(p):
    p=np.asarray(p,float)
    if not np.isfinite(p).all() or not ((p>0)&(p<1)).all():raise ValueError("invalid interior probabilities")
    return logit(p)

def calibrate(p,theta):
    a,b=np.asarray(theta,float)
    if b<=0:raise ValueError("not monotone")
    return expit(a+b*margin(p))

def learn(p,y,site,objective):
    x=margin(p);y=np.asarray(y,float)
    if len(x)!=len(y) or not np.isin(y,[0.,1.]).all() or len(set(y))!=2:raise ValueError("labels")
    g,sites=pd.factorize(site,sort=True)
    if (g<0).any() or len(sites)<2:raise ValueError("site identity")
    n=np.bincount(g);r=np.bincount(g,weights=y)/n
    wt=np.ones(len(y))/len(y) if objective=="row_log" else 1/(len(n)*n[g])
    def loss_grad(theta):
        a,b=theta;eta=a+b*x;p=expit(eta)
        if objective in ("row_log","site_log"):
            loss=float(np.sum(wt*(np.logaddexp(0,eta)-y*eta)))
            v=wt*(p-y)
        elif objective=="site_mean":
            delta=np.bincount(g,weights=p)/n-r
            loss=float(np.mean(delta**2))
            v=2*delta[g]*p*(1-p)/(len(n)*n[g])
        else:raise ValueError("objective")
        return loss,np.array([v.sum(),np.dot(v,x)])
    scale=max(loss_grad([0,1])[0],1e-12)
    def fun(theta):
        l,grad=loss_grad(theta);diff=np.asarray(theta)-[0,1]
        return l/scale+PENALTY*np.dot(diff,diff),grad/scale+2*PENALTY*diff
    candidates=[minimize(fun,np.array(start,float),jac=True,bounds=BOUNDS,method="L-BFGS-B",
         options={"maxiter":500,"ftol":1e-12,"gtol":1e-8}) for start in [(0,1),(-1,.5),(1,2)]]
    good=[m for m in candidates if m.success and np.isfinite(m.fun)]
    if not good:raise RuntimeError("source optimization failed")
    m=min(good,key=lambda r:r.fun)
    if m.fun>1+1e-8:raise ValueError("source objective worse than original")
    return dict(theta=m.x.tolist(),objective=objective,normalized_penalized_loss=float(m.fun),
        original_loss=float(scale),fitted_loss=float(loss_grad(m.x)[0]),sites=len(n),rows=len(y))

def transform_scores(d,cal,rate):
    z=d[KEYS].copy()
    for k in BASE:
        for method in METHODS:
            name=k+"__"+method
            z[name]=d[k].to_numpy(float) if method=="original" else calibrate(d[k],cal[k][method]["theta"])
            z["half_"+name]=.5*z[name]+.5*rate
    return z

def evaluate(d,sites,prev):
    names=[prefix+k+"__"+method for prefix in ("","half_") for k in BASE for method in METHODS]
    r=dict(counts=counts(d),event_gate=enough(d,30),event={},site={},contrasts={})
    q=d.groupby("STATION").agg(n=("fog","size"),observed=("fog","mean"),**{k:(k,"mean") for k in names}).reset_index()
    q=sites.merge(q,on="STATION",validate="one_to_one")
    if len(q)!=len(sites) or not q.n.eq(q.matched_n).all():raise ValueError("fixed site support")
    r["site_support"]=dict(sites=len(q),zones=int(q.zone.nunique()),positive=int(q.ref_fog.gt(0).sum()))
    r["site"]["observed"]=site_metrics(q.ref_rate,q.observed)
    for k in names:
        a=metrics(d.fog,d[k],prev)
        r["event"][k]=dict(auc=a.get("roc_auc"),bss=a.get("brier_skill"),
            within=auc_parts(d,k,"STATION").get("within_auc"),site_mean_brier=brier_parts(d,k,"STATION")[0])
        r["site"][k]=dict(same_hour=site_metrics(q.observed,q[k]),reference=site_metrics(q.ref_rate,q[k]))
    for prefix in ("","half_"):
        for k in BASE:
            original=prefix+k+"__original"
            for method in OBJECTIVES:
                name=prefix+k+"__"+method
                if not np.isclose(r["event"][original]["auc"],r["event"][name]["auc"],rtol=0,atol=1e-10):
                    raise ValueError("monotone AUC identity")
            for a,b in [("original","row_log"),("row_log","site_log"),("site_log","site_mean"),("original","site_mean")]:
                x,y=prefix+k+"__"+a,prefix+k+"__"+b
                r["contrasts"][x+"__"+y]=dict(event=cluster_gain(d,x,y,"STATION"),
                    same_hour=gain(q.assign(observed_rate=q.observed),x,y),
                    reference=gain(q.assign(observed_rate=q.ref_rate),x,y))
    return r,q

def run(parent,source,shards,matched,local,out):
    parent,source,shards,matched,local,out=map(pathlib.Path,(parent,source,shards,matched,local,out))
    out.mkdir(parents=True,exist_ok=True)
    p=json.loads((parent/"summary.json").read_text())
    s=json.loads((source/"summary.json").read_text())
    m=json.loads((matched/"summary.json").read_text())
    if s["status"]!="fixed_2024_augmented_night_source_rows" or m["status"]!="retrospective_matched_local_weather_learning":
        raise ValueError("archive provenance")
    ver=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        xgboost=xgb.__version__,joblib=joblib.__version__)
    b=joblib.load(matched/"models.joblib")
    if p["versions"]!=ver or b["versions"]!=ver or not np.isclose(b["rate"],s["rate"],rtol=0,atol=1e-12):raise ValueError("runtime or model identity")
    rate=b["rate"]
    d=read(source/"source_rows.csv.gz")
    paths=sorted(shards.rglob("local_weather.csv.gz"))
    if len(paths)!=4:raise ValueError("four local source shards")
    w=pd.concat([read(x) for x in paths],ignore_index=True)
    if w.duplicated(KEYS).any() or len(w)!=len(d):raise ValueError("source key count")
    d=d.merge(w,on=KEYS,how="left",validate="one_to_one",indicator=True)
    if not d._merge.eq("both").all():raise ValueError("source key mismatch")
    ok=np.isfinite(d[OBS+["obs_depression_K"]].to_numpy(float)).all(axis=1)
    if int(ok.sum())!=13653 or counts(d[d.split.eq("cal")&ok])!=m["cal"] or counts(d[d.split.eq("train")&ok])!=m["train"]:
        raise ValueError("V0.25 complete source role replay")
    c=d[d.split.eq("cal")&ok].copy()
    # Common >=5-label site support, fixed without consulting target.
    c=c[c.STATION.map(c.STATION.value_counts()).ge(5)].copy()
    report=dict(status="blocked_site_calibration_support",source_cal=counts(c),
        min_site_labels=5,penalty=PENALTY,bounds=BOUNDS,models={},groups={},
        warning="Source site means are sparse observed report rates, not long-term truth. All 2017 targets previously inspected; no target fitting. Fixed monotone transforms preserve event AUC, not necessarily site ranking. Diagnostic only, no annual or ecological release.")
    if not enough(c,15) or c.STATION.nunique()<30:
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True);return
    for k in BASE:
        variant=next(v for v in ("native","local_thermo","local_all") if k.endswith("_"+v))
        c[k]=predict(b["models"][k],substitute(c,variant))
        report["models"][k]={obj:learn(c[k],c.fog,c.STATION,obj) for obj in OBJECTIVES}
    report["status"]="retrospective_site_objective_calibration"
    (out/"calibrators.json").write_text(json.dumps(report["models"],indent=2,allow_nan=False))
    print(json.dumps(dict(source_cal=report["source_cal"],models=report["models"]),allow_nan=False),flush=True)
    # Read the already archived V0.25 target scores only after freezing source fits.
    q=read(matched/"event_predictions.csv.gz")
    if (len(q),int(q.fog.sum()),q.STATION.nunique())!=(23192,246,54) or not q.slot.dt.year.eq(2017).all() or q.duplicated(KEYS).any():
        raise ValueError("target archive")
    if set(q.STATION)&set(d.STATION) or set(blocks(q.LONGITUDE,q.LATITUDE))&set(blocks(d.LONGITUDE,d.LATITUDE)):
        raise ValueError("target source overlap")
    z=transform_scores(q,report["models"],rate)
    q=q.merge(z,on=KEYS,validate="one_to_one")
    for k in BASE:
        if not np.allclose(q["half_"+k+"__original"],q["half_"+k],rtol=0,atol=1e-12):raise ValueError("original score replay")
    q["day"]=q.slot.dt.strftime("%Y-%m-%d");q["block"]=blocks(q.LONGITUDE,q.LATITUDE)
    sites=read(local/"site_substitution.csv.gz")
    prev=p["regimes"]["night"]["reference_prevalence"]
    outputs=[]
    for group,n,m0 in [("all",54,46),("new_test_block",47,40)]:
        a=sites[sites.group.eq(group)].copy()
        if len(a)!=n or int(a.eligible.sum())!=m0:raise ValueError("fixed target cohort")
        v=q[q.STATION.isin(a.STATION)].copy()
        r,t=evaluate(v,a[a.eligible][["STATION","zone","ref_rate","ref_fog","matched_n"]],prev)
        report["groups"][group]=r;outputs.append(t.assign(group=group))
        print(json.dumps(dict(group=group,counts=r["counts"],site_support=r["site_support"],
            event={k:{f:m[f] for f in ("auc","bss","within")} for k,m in r["event"].items()},
            site={k:m.get("reference",m) for k,m in r["site"].items()},
            contrasts=r["contrasts"]),allow_nan=False),flush=True)
    pd.concat(outputs,ignore_index=True).to_csv(out/"site_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","source","shards","matched","local","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
