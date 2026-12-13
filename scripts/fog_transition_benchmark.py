"""V0.51: one-hour fog transition benchmark on archived observed weather.

2021 reused outcomes; heldout blocks AND weeks for diagnostic evaluation.
Prior station meteorology is not a globally available grid predictor. Compare
one-step weather-only, observed-state transition and label-free propagation.
"""
import argparse,hashlib,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_transition import propagate
from kiri.satellite_metrics import solar_elevation
from scripts.satellite_station_panel import heldout
from scripts.weather_only_transfer import fit,predict
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.transfer_decomposition import auc_parts
from kiri.probability_diagnostics import calibration_diagnostics
KEYS=["STATION","slot"]
WEATHER=["t_K","td_K","depression_K","wind_ms"]
FS=["t_K_lag1","depression_K_lag1","wind_ms_lag1","delta_t_K","delta_td_K","delta_depression_K",
    "ELEVATION","sun_lag1","hour_sin","hour_cos","season_sin","season_cos"]
REQ=["t_K_lag1","td_K_lag1","depression_K_lag1"]
def week_role(t):
    # Outcome-blind chronological blocks. A whole UTC week has one role.
    # Interleaved weeks give all roles season coverage; not a future-year test.
    k=int((pd.Timestamp(t)-pd.Timestamp("2021-01-01",tz="UTC")).total_seconds()//(7*86400))
    return ("train","train","train","cal","test")[k%5]

def read(root,name,cols=None):
    paths=sorted(pathlib.Path(root).rglob(name))
    if len(paths)!=4:raise ValueError("four pinned shards "+name)
    d=pd.concat([pd.read_csv(x,usecols=cols,dtype={"STATION":str},low_memory=False) for x in paths],ignore_index=True)
    for k in ("slot","time"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2021).all():raise ValueError("archive identity")
    return d

def build(d,w,plan):
    # Full metadata hourly lattice, even when the target visibility report
    # is absent. Actual observations joined only as features/labels by key.
    keys=KEYS+["time","REPORT_TYPE"]
    m=d.merge(w[keys+WEATHER],on=keys,how="left",validate="one_to_one")
    if len(m)!=len(d):raise ValueError("weather row identity")
    first=pd.Timestamp("2021-01-01",tz="UTC")
    slots=pd.date_range(first,periods=8760,freq="h")
    roles=np.array([week_role(t) for t in slots],object)
    by={k:v for k,v in m.groupby("STATION")}
    frames=[]
    for r in plan.to_dict("records"):
        sid=r["id"]
        if sid not in by:continue
        q=by[sid]
        if not q.block.eq(r["block"]).all() or not q.heldout_block.eq(heldout(r["block"])).all():raise ValueError("block mismatch")
        z=pd.DataFrame({"slot":slots}).merge(q[["slot","time","fog"]+WEATHER],on="slot",how="left",validate="one_to_one")
        z["STATION"]=sid;z["block"]=r["block"];z["heldout"]=heldout(r["block"]);z["ELEVATION"]=float(r["elevation_m"])
        z["role"]=roles;z["day"]=z.slot.dt.strftime("%Y-%m-%d")
        # The target nominal hour is at least 40 minutes after the latest
        # allowed prior observation; actual target report can be 20 min early.
        for lag in (1,3):
            for f in WEATHER+["time","fog","role"]:
                z[f+"_lag"+str(lag)]=z[f].shift(lag)
        dt=(z.slot-z.time_lag1).dt.total_seconds()/60
        valid=dt.between(40,80)&z.role.eq(z.role_lag1)
        delta=(z.time_lag1-z.time_lag3).dt.total_seconds()/60
        change_ok=delta.between(90,150)&z.role.eq(z.role_lag3)
        for f in ("t_K","td_K","depression_K"):
            z["delta_"+f]=(z[f+"_lag1"]-z[f+"_lag3"]).where(change_ok)
        # Astronomical and calendar features known before target report.
        t=z.slot-pd.Timedelta(hours=1)
        z["sun_lag1"]=solar_elevation(t.dt,float(r["LON"]),float(r["LAT"]))
        h=2*np.pi*((t.dt.hour+float(r["LON"])/15)%24)/24
        season=2*np.pi*(t.dt.dayofyear-1)/365.
        z["hour_sin"]=np.sin(h);z["hour_cos"]=np.cos(h)
        z["season_sin"]=np.sin(season);z["season_cos"]=np.cos(season)
        # Eligibility does not depend on current/previous fog labels.
        z=z[valid].dropna(subset=REQ).copy()
        dt_actual=(z.time-z.time_lag1).dt.total_seconds()/60
        z["known_transition"]=z.fog.isin([0,1])&z.fog_lag1.isin([0,1])&dt_actual.between(30,90)
        frames.append(z[KEYS+["block","heldout","role","day","fog","fog_lag1","known_transition"]+FS])
    if not frames:raise ValueError("no supported prior weather")
    return pd.concat(frames,ignore_index=True)

def assess(q,p,prev):
    if not len(q):return {"counts":counts(q)}
    return dict(counts=counts(q),passes_label_gate=enough(q,30),metrics=metrics(q.fog,q[p],prev),
        calibration=calibration_diagnostics(q.fog,q[p]),station_auc=auc_parts(q,p,"STATION"))

def run(obs,weather,planroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=read(obs,"hourly.csv.gz",["STATION","slot","time","REPORT_TYPE","fog","block","heldout_block"])
    if int(d.fog.notna().sum())!=1152639 or not d.fog.dropna().isin([0,1]).all():raise ValueError("wrong V0.29 labels")
    w=read(weather,"weather.csv.gz")
    plan=pd.read_csv(pathlib.Path(planroot)/"station_plan.csv",dtype={"id":str})
    if len(plan)!=240 or plan.id.duplicated().any() or set(d.STATION)-set(plan.id):raise ValueError("wrong station plan")
    q=build(d,w,plan)
    fitq=q[q.known_transition&~q.heldout].copy()
    tr=fitq[fitq.role.eq("train")];ca=fitq[fitq.role.eq("cal")]
    te=q[q.heldout&q.role.eq("test")].sort_values(KEYS).copy()
    if set(tr.STATION)&set(te.STATION) or set(ca.STATION)&set(te.STATION) or set(tr.day)&set(ca.day) or set(tr.day)&set(te.day) or set(ca.day)&set(te.day):
        raise ValueError("space/time role leakage")
    report=dict(status="blocked_support",source_runs=[48977944829,48979769011],
        feature_rows=len(q),train=counts(tr),cal=counts(ca),test_feature_rows=len(te),transition_fit_roles={})
    ok=enough(tr,30) and enough(ca,15)
    for state in (0,1):
        x=tr[tr.fog_lag1.eq(state)];y=ca[ca.fog_lag1.eq(state)]
        report["transition_fit_roles"][str(state)]={"train":counts(x),"cal":counts(y)}
        ok &= enough(x,30) and enough(y,15)
    if not ok or not len(te):
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report));return
    # Same HGB + Platt recipe, same training/cal rows for all methods.
    base=fit(tr,ca,FS)
    transitions=[fit(tr[tr.fog_lag1.eq(state)],ca[ca.fog_lag1.eq(state)],FS) for state in (0,1)]
    prev=float(tr.fog.mean());report["training_prevalence"]=prev
    te["baseline"]=predict(base,te);te["q01"]=predict(transitions[0],te);te["q11"]=predict(transitions[1],te)
    # Reset at station/gap/week boundary; propagate without target or lagged labels.
    pieces=[]
    for _,g in te.groupby("STATION",sort=False):
        v=g.copy()
        linked=v.slot.diff().eq(pd.Timedelta(hours=1))&v.role.eq(v.role.shift())&v.slot.map(week_role).eq("test")
        v["recursive"],v["hours_since_reset"]=propagate(v.q01,v.q11,v.baseline,linked)
        pieces.append(v)
    te=pd.concat(pieces,ignore_index=True)
    te["observed_state"]=np.where(te.known_transition,np.where(te.fog_lag1.eq(1),te.q11,te.q01),np.nan)
    common=te[te.known_transition].copy()
    labelled=te[te.fog.isin([0,1])].copy()
    report.update(status="evaluated_reused_2021_block_week_holdout",test_labelled=counts(labelled),test_known_transition=counts(common),
       common_groups={},label_free_groups={})
    for name,z in [("all",common),("onset_from_nonfog",common[common.fog_lag1.eq(0)]),
                   ("persistence_from_fog",common[common.fog_lag1.eq(1)])]:
        r={"counts":counts(z),"models":{},"paired":{}}
        if enough(z,30):
            for f in ("baseline","observed_state","recursive"):r["models"][f]=assess(z,f,prev)
            # Within-state reference is the matching transition frequency from
            # training, not the marginal fog prevalence.
            if name!="all":
                st=0 if name=="onset_from_nonfog" else 1
                rr=float(tr[tr.fog_lag1.eq(st)].fog.mean())
                r["conditional_train_reference"]=rr
                r["conditional_skill"]={f:metrics(z.fog,z[f],rr)["brier_skill"] for f in ("baseline","observed_state","recursive")}
            for f in ("observed_state","recursive"):
                r["paired"][f]={k:paired_delta(z,"baseline",f,k) for k in ("day","STATION","block")}
        report["common_groups"][name]=r
    for name,z in [("all",labelled),("after_ge6_unlabelled_propagation_steps",labelled[labelled.hours_since_reset.ge(6)]),
                   ("previous_label_unknown_or_time_mismatch",labelled[~labelled.known_transition])]:
        r={"counts":counts(z),"models":{},"paired":{}}
        if enough(z,30):
            for f in ("baseline","recursive"):r["models"][f]=assess(z,f,prev)
            r["paired"]={k:paired_delta(z,"baseline","recursive",k) for k in ("day","STATION","block")}
        report["label_free_groups"][name]=r
    fields=KEYS+["block","day","fog","fog_lag1","known_transition","baseline","q01","q11","recursive","observed_state","hours_since_reset"]
    te[fields].to_csv(out/"test_predictions.csv.gz",index=False)
    report["warning"]="All 2021 outcomes were previously inspected in persistence audits. New fixed heldout blocks/weeks diagnose transition modeling, not untouched year or operational global forecast. Inputs are prior observed station T/Td/wind and metadata, not ERA5 or satellite prediction. Both endpoints' known label selection used for fit and common evaluation; recursive probabilities are generated without ANY fog labels and reset on feature gaps. Conditional state models only evaluated at supported label counts. No true duration, annual exposure or ecology map."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("obs","weather","planroot","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.obs,a.weather,a.planroot,a.out)
