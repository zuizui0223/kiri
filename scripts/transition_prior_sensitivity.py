"""V0.57 frozen source-prior sensitivity on archived temporal predictions.

The calibration period's fog prior differs from the training period. Move
odds toward the training prior without using test labels. A factorial design
separates onset, reset and persistence corrections. All panels previously
inspected: exploratory, not a new independent validation.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.transition_prior import offsets_from_summary,shift_odds
from kiri.fog_transition import propagate
from kiri.fog_run_probability import window_probability
from scripts.external_profile_benchmark import counts,enough
from scripts.weather_calibrate import metrics
KEYS=["STATION","slot"]
VARIANTS={"raw":(),"onset_only":("q01",),"reset_only":("baseline",),
          "onset_reset":("q01","baseline"),"all_priors":("q01","baseline","q11")}
# Fixed primary contrasts, never rank-select a model for future use.
CONTRASTS=[("raw","onset_only"),("raw","reset_only"),("onset_only","onset_reset"),("onset_reset","all_priors")]

def bootstrap_gain(d,a,b,group):
    delta=(d[a]-d.fog)**2-(d[b]-d.fog)**2
    x=pd.DataFrame({"group":d[group],"delta":delta}).groupby("group").delta.agg(["sum","size"]).to_numpy(float)
    if len(x)<5:return None
    rng=np.random.default_rng(57)
    z=x[rng.integers(0,len(x),size=(1000,len(x)))].sum(axis=1)
    return dict(gain=float(delta.mean()),clusters=len(x),ci95=np.quantile(z[:,0]/z[:,1],[.025,.975]).tolist())

def evaluate(d,names,ref,contrasts=()):
    r=dict(counts=counts(d),gate=enough(d,30),models={},paired={})
    if not r["gate"]:return r
    for k in names:r["models"][k]=metrics(d.fog,d[k],ref)
    for a,b in contrasts:r["paired"][a+"__"+b]={g:bootstrap_gain(d,a,b,g) for g in ("day","STATION","block")}
    return r

def load_point(root,year,external):
    name="predictions.csv.gz" if external else "test_predictions.csv.gz"
    d=pd.read_csv(pathlib.Path(root)/name,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(year).all() or not d.fog.dropna().isin([0,1]).all():raise ValueError("wrong point parent")
    if external:
        if len(d)!=561600:raise ValueError("external denominator")
        d["previous"]=d.lag1
    else:
        if len(d)!=26100:raise ValueError("2021 denominator")
        d["previous"]=d.fog_lag1.where(d.known_transition.eq(True))
    for k in ("baseline","q01","q11","recursive"):
        if not d[k].between(0,1).all():raise ValueError("invalid frozen probability")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    return d

def score_sequences(d,offsets,with_windows):
    points=[];windows={k:[] for k in (2,3,6)}
    max_replay=0.
    for _,g in d.sort_values(KEYS).groupby("STATION",sort=False):
        q=g.copy()
        linked=(q.slot.diff().eq(pd.Timedelta(hours=1))&q.window.eq(q.window.shift())).to_numpy()
        c=q.baseline.to_numpy(float);a=q.q01.to_numpy(float);b=q.q11.to_numpy(float)
        inputs={"baseline":c,"q01":a,"q11":b}
        corrected={k:shift_odds(p,offsets[k]["offset"]) for k,p in inputs.items()}
        if with_windows:
            z={k:q[KEYS+["window","block","day"]].copy() for k in windows}
        for name,adjust in VARIANTS.items():
            c1,a1,b1=(corrected[k] if k in adjust else inputs[k] for k in ("baseline","q01","q11"))
            p,age=propagate(a1,b1,c1,linked)
            if name=="raw":
                max_replay=max(max_replay,float(np.max(abs(p-q.recursive.to_numpy()))))
                if not np.array_equal(age,q.hours_since_reset.to_numpy()):raise ValueError("reset replay mismatch")
            q[name]=p
            if with_windows:
                for k in windows:z[k][name]=window_probability(p,b1,linked,k)
        if with_windows:
            for k in windows:windows[k].append(z[k])
        points.append(q)
    if max_replay>1e-10:raise ValueError("raw recursion replay mismatch")
    return pd.concat(points,ignore_index=True),{k:pd.concat(v,ignore_index=True) for k,v in windows.items() if v},max_replay

def run(external,training,out):
    external=pathlib.Path(external);training=pathlib.Path(training);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s=json.loads((training/"summary.json").read_text())
    j=json.loads((external/"summary.json").read_text())
    if s["status"]!="evaluated_era5_only_reused_2021_calendar" or j["status"]!="frozen_2021_era5_transition_external_2019":raise ValueError("wrong source")
    if json.loads((training/"replay.json").read_text())["status"]!="verified_2021_frozen_replay":raise ValueError("unverified model")
    offsets=offsets_from_summary(s)
    prev=float(s["training_prevalence"]);p11=float(s["training_persistence"])
    report=dict(status="exploratory_source_prior_transition_sensitivity",source_run=49047898112,offsets=offsets,point={},conditional={},windows={})
    cols=KEYS+["block","day","fog","previous","baseline","q01","q11","hours_since_reset",*VARIANTS]
    table=[]
    for panel,root,year,ext in [("regional2021",training,2021,False),("external2019",external,2019,True)]:
        d=load_point(root,year,ext)
        q,w,replay=score_sequences(d,offsets,ext)
        a=q[q.fog.isin([0,1])].copy()
        expected=(171929,1314) if ext else (15467,60)
        if (len(a),int(a.fog.sum()))!=expected:raise ValueError("label denominator mismatch")
        rec={"raw_replay_max_abs":replay,"all":evaluate(a,list(VARIANTS),prev,CONTRASTS)}
        rec["after_ge6_steps"]=evaluate(a[a.hours_since_reset.ge(6)],list(VARIANTS),prev,CONTRASTS)
        if ext:
            for band,v in a.groupby("elevation_band"):rec[band]=evaluate(v,list(VARIANTS),prev)
        report["point"][panel]=rec
        cond=a[a.previous.isin([0,1])].copy()
        report["conditional"][panel]={}
        for state,f in [(0,"q01"),(1,"q11")]:
            z=cond[cond.previous.eq(state)].copy()
            z["raw_state"]=z[f]
            z["prior_adjusted"]=shift_odds(z[f],offsets[f]["offset"])
            ref=offsets[f]["training_prior"]
            report["conditional"][panel][str(state)]=evaluate(z,["raw_state","prior_adjusted"],ref,[("raw_state","prior_adjusted")])
        table.append(q[cols].assign(panel=panel))
        if not ext:continue
        archived=pd.read_csv(external/"window_predictions.csv.gz",usecols=KEYS+["window","window_reports","fog","dynamic","fixed","independent_recursive","elevation_band"],dtype={"STATION":str},low_memory=False)
        archived.slot=pd.to_datetime(archived.slot,utc=True,errors="raise")
        if archived.duplicated(KEYS+["window_reports"]).any() or set(archived.window_reports)!={2,3,6}:raise ValueError("window archive identity")
        out_windows=[]
        for k,expected in [(2,(126117,550)),(3,(118538,342)),(6,(100812,94))]:
            x=archived[archived.window_reports.eq(k)&archived.fog.isin([0,1])].copy()
            z=x.merge(w[k],on=KEYS+["window"],how="left",validate="one_to_one")
            if (len(z),int(z.fog.sum()))!=expected or not z[list(VARIANTS)].notna().all().all() or not np.allclose(z.raw,z.dynamic,atol=1e-10,rtol=0):raise ValueError("window replay mismatch")
            names=[*VARIANTS,"fixed","independent_recursive"]
            r={"all":evaluate(z,names,prev*p11**(k-1),CONTRASTS+[("fixed","onset_only"),("independent_recursive","onset_only")])}
            for band,v in z.groupby("elevation_band"):r[band]=evaluate(v,names,prev*p11**(k-1))
            report["windows"][str(k)]=r
            out_windows.append(z[KEYS+["window_reports","block","fog",*names]])
        pd.concat(out_windows,ignore_index=True).to_csv(out/"window_sensitivity.csv.gz",index=False)
    pd.concat(table,ignore_index=True).to_csv(out/"point_sensitivity.csv.gz",index=False)
    report["warning"]="Source-prior sensitivity, not calibrated target probabilities. Uses only 2021 training/calibration label frequencies to set fixed log-odds offsets, assuming class-conditional score transport; that assumption is unverified. 2019 and 2021 evaluation panels already inspected. No target-year fit, no threshold or winner selection. All variants compared on same rows; q11 correction is sensitivity, not recommended operational adjustment. Unknown labels not fed into recurrence. Joint probabilities describe consecutive nominal hourly reports with sequential weather, not continuous fog or advance forecast. No release of annual or fine-grid exposure."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={"point":{p:{k:r for k,r in v.items() if k in ("all","after_ge6_steps","raw_replay_max_abs")} for p,v in report["point"].items()},"conditional":report["conditional"],"windows":{k:v["all"] for k,v in report["windows"].items()}}
    print(json.dumps(dict(status=report["status"],offsets=offsets,**compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("external","training","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.external,a.training,a.out)
