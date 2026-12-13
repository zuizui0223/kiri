"""V0.55: frozen 2021 ERA5 temporal models on new 2019 contiguous calendar."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.era5_transition_calendar import add_lag_features,KEYS
from kiri.fog_transition import propagate
from kiri.fog_run_probability import smooth,conditional_coupling,window_probability,observed_windows
from scripts.external_temporal_support import get_plan
from scripts.era5_transition_benchmark import evaluate as train_replay,acquire
from scripts.fog_transition_benchmark import FS,REQ,assess
from scripts.weather_only_transfer import predict
from scripts.external_profile_benchmark import counts,enough,paired_delta
YEAR=2019
def read(path,year=YEAR):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(year).all():raise ValueError("invalid keys "+str(path))
    return d

def freeze(root,weather,obs,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    train_replay(root,weather,obs,out,6,export_models=True)
    a=read(out/"test_predictions.csv.gz",2021)
    b=read(pathlib.Path(prior)/"test_predictions.csv.gz",2021)
    cols=["baseline","q01","q11","smoothed","recursive","observed_state","hours_since_reset","fog","fog_lag1"]
    q=a[KEYS+cols].merge(b[KEYS+cols],on=KEYS,validate="one_to_one",suffixes=("","_old"))
    if len(q)!=26100 or len(q)!=len(a) or len(q)!=len(b):raise ValueError("replay count")
    for k in cols:
        if not np.allclose(q[k],q[k+"_old"],atol=1e-10,rtol=0,equal_nan=True):raise ValueError("model replay "+k)
    u=json.loads((out/"summary.json").read_text());v=json.loads((pathlib.Path(prior)/"summary.json").read_text())
    for k in ("training_prevalence","training_persistence","fixed_coupling_strength"):
        if not np.isclose(u[k],v[k],atol=1e-12,rtol=0):raise ValueError("parameter replay "+k)
    (out/"replay.json").write_text(json.dumps(dict(status="verified_2021_frozen_replay",rows=len(q),source_run=49046478737),indent=2))
    print(json.dumps(dict(status="verified_2021_frozen_replay",rows=len(q))))

def plan(root,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,c=get_plan(root,trainplan)
    q=s.rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    q=q[["STATION","LONGITUDE","LATITUDE","ELEVATION","block","zone"]].merge(c,how="cross")
    if len(q)!=599040 or q.duplicated(KEYS).any():raise ValueError("wrong plan")
    q.to_csv(out/"queries.csv.gz",index=False)
    print(json.dumps(dict(status="outcome_blind_2019_hourly_weather_plan",rows=len(q),sites=int(q.STATION.nunique()),hours=int(q.slot.nunique()))))

def score(q,names,prev,contrasts=()):
    r=dict(counts=counts(q),gate=enough(q,30),models={},paired={})
    if not r["gate"]:return r
    for m in names:r["models"][m]=assess(q,m,prev)
    for a,b in contrasts:r["paired"][a+"__"+b]={g:paired_delta(q,a,b,g) for g in ("day","STATION","block")}
    return r

def evaluate(root,weather,labels,model,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    model=pathlib.Path(model);labels=pathlib.Path(labels)
    if json.loads((model/"replay.json").read_text())["status"]!="verified_2021_frozen_replay":raise ValueError("unverified model")
    bundle=joblib.load(model/"transition_models.joblib")
    if bundle["features"]!=FS:raise ValueError("feature drift")
    f=read(pathlib.Path(root)/"queries.csv.gz")
    if len(f)!=599040 or "fog" in f:raise ValueError("wrong planned denominator")
    paths=sorted(pathlib.Path(weather).rglob("weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six weather shards required")
    w=pd.concat([read(p) for p in paths],ignore_index=True)
    if w.duplicated(KEYS).any() or "fog" in w or not w[KEYS].merge(f[KEYS],on=KEYS,how="left",indicator=True)._merge.eq("both").all():raise ValueError("weather identity")
    d=add_lag_features(f.merge(w,on=KEYS,how="left",validate="one_to_one"))
    d["feature_ok"]=d[REQ+["wind_ms_lag1"]].notna().all(axis=1)&d.hour_in_window.ge(3)
    target=d[d.hour_in_window.ge(3)]
    if target.feature_ok.mean()<.8:raise RuntimeError("feature coverage gate")
    te=d[d.feature_ok].sort_values(KEYS).copy()
    prev=bundle["reference"];p11=bundle["training_persistence"];strength=bundle["coupling_strength"]
    te["baseline"]=predict(bundle["base"],te)
    te["q01"]=predict(bundle["transitions"][0],te);te["q11"]=predict(bundle["transitions"][1],te)
    parts=[];windows={k:[] for k in (2,3,6)}
    # Compute every prediction, including unknown labels, BEFORE opening labels.
    for _,v in te.groupby("STATION",sort=False):
        v=v.copy()
        link=(v.slot.diff().eq(pd.Timedelta(hours=1))&v.window.eq(v.window.shift())).to_numpy()
        v["recursive"],v["hours_since_reset"]=propagate(v.q01,v.q11,v.baseline,link)
        v["smoothed"]=smooth(v.baseline,link,strength)
        parts.append(v)
        a=v.baseline.to_numpy();b=v.recursive.to_numpy()
        fixed=np.r_[0.,conditional_coupling(b[:-1],b[1:],strength)]
        for k in windows:
            z=v[KEYS+["block","window","hour_in_window","ELEVATION"]].copy()
            z["independent"]=window_probability(a,a,link,k)
            z["independent_recursive"]=window_probability(b,b,link,k)
            z["fixed"]=window_probability(b,fixed,link,k)
            z["dynamic"]=window_probability(b,v.q11,link,k)
            windows[k].append(z)
    te=pd.concat(parts,ignore_index=True)
    lab=read(labels/"window_label_support.csv.gz")
    if len(lab)!=len(f) or int(lab.fog.notna().sum())!=182720 or int(lab.fog.eq(1).sum())!=1423:raise ValueError("wrong frozen external labels")
    if not lab.fog.dropna().isin([0,1]).all():raise ValueError("invalid labels")
    # V0.54 geometry checks were label-independent. Confirm the actual
    # retrieved native cell agrees with its metadata-derived nearest cell.
    cell=lambda x:np.floor(x*4+.5)/4
    geo=(te.native_lat-cell(te.LATITUDE)).abs().le(1e-6)&((te.native_lon-cell(te.LONGITUDE)+180)%360-180).abs().le(1e-6)
    te["native_geometry_ok"]=geo
    q=te.merge(lab[KEYS+["fog","lag1","run2","run3","run6"]],on=KEYS,how="left",validate="one_to_one")
    q["fog"]=q.fog.where(q.native_geometry_ok)
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    q["elevation_band"]=np.select([q.ELEVATION.ge(1500),q.ELEVATION.ge(500)],["high1500","mid500"],"low500")
    q["observed_state"]=np.where(q.fog.isin([0,1])&q.lag1.isin([0,1]),np.where(q.lag1.eq(1),q.q11,q.q01),np.nan)
    a=q[q.fog.isin([0,1])].copy()
    pointnames=["baseline","smoothed","recursive"]
    pointpairs=[("baseline","smoothed"),("baseline","recursive"),("smoothed","recursive")]
    report=dict(status="frozen_2021_era5_transition_external_2019",source_model_run=49046478737,source_label_run=49047217857,
       planned_rows=len(f),target_rows=len(target),retrieved_rows=len(w),feature_rows=len(q),feature_fraction=len(q)/len(target),
       native_geometry_mismatch_rows=int((~q.native_geometry_ok).sum()),point={},windows={})
    report["point"]["all"]=score(a,pointnames,prev,pointpairs)
    report["point"]["after_ge6_steps"]=score(a[a.hours_since_reset.ge(6)],pointnames,prev,pointpairs)
    report["point"]["observed_state_comparator"]=score(a[a.observed_state.notna()],pointnames+["observed_state"],prev,[("baseline","observed_state")])
    for k,g in a.groupby("elevation_band"):report["point"][k]=score(g,pointnames,prev)
    tables=[]
    for k,parts in windows.items():
        z=pd.concat(parts,ignore_index=True)
        names=["independent","independent_recursive","fixed","dynamic"]
        z=z[z[names].notna().all(axis=1)].copy()
        # Every k-report label must have known actual report spacing from
        # V0.54, and native geometry must match at ALL k endpoints.
        base=q[KEYS+["native_geometry_ok"]].copy()
        ok=np.ones(len(z),bool)
        for j in range(k):
            v=base.copy();v.slot-=pd.Timedelta(hours=j)
            match=z[KEYS].merge(v,on=KEYS,how="left",validate="one_to_one")
            ok &= match.native_geometry_ok.eq(True).to_numpy()
        z=z.merge(lab[KEYS+["run"+str(k)]],on=KEYS,how="left",validate="one_to_one")
        z["fog"]=z["run"+str(k)].where(ok)
        z["day"]=z.slot.dt.strftime("%Y-%m-%d")
        z["elevation_band"]=np.select([z.ELEVATION.ge(1500),z.ELEVATION.ge(500)],["high1500","mid500"],"low500")
        v=z[z.fog.isin([0,1])].copy()
        contrasts=[("independent","dynamic"),("independent_recursive","fixed"),("fixed","dynamic")]
        r=dict(planned_windows=int(f.hour_in_window.between(3,48-k).sum()),feature_windows=len(z),known_windows=len(v),
            groups={"all":score(v,names,prev*p11**(k-1),contrasts)})
        for band,g in v.groupby("elevation_band"):r["groups"][band]=score(g,names,prev*p11**(k-1))
        report["windows"][str(k)]=r;tables.append(z.assign(window_reports=k))
    q[KEYS+["block","window","hour_in_window","ELEVATION","elevation_band","native_geometry_ok","fog","lag1","baseline","smoothed","recursive","q01","q11","hours_since_reset"]].to_csv(out/"predictions.csv.gz",index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/"window_predictions.csv.gz",index=False)
    report["warning"]="New 2019 calendar and stations/blocks excluded from 2021 fit. Model refitted only for deterministic replay from archived 2021 training/calibration, then frozen. No 2019 parameter fit. 2019 label feasibility already inspected; not untouched for all hypotheses. Scores use coarse ERA5, not actual local temperature or continuous fog. Unknown reports remain unknown, all planned denominator retained. Sequential joint probabilities are not advance forecasts, annual exposure, or fine-scale validity."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact=lambda r:dict(counts=r["counts"],gate=r["gate"],models={k:v["metrics"] for k,v in r["models"].items()},paired=r["paired"])
    print(json.dumps(dict(status=report["status"],planned=report["planned_rows"],feature_fraction=report["feature_fraction"],point={k:compact(v) for k,v in report["point"].items()},windows={k:dict(feature_windows=v["feature_windows"],known_windows=v["known_windows"],groups={g:compact(z) for g,z in v["groups"].items()}) for k,v in report["windows"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    modes={"freeze":["root","weather","obs","prior","out"],"plan":["root","trainplan","out"],"acquire":["root","out"],"evaluate":["root","weather","labels","model","out"]}
    for m,fields in modes.items():
        a=sub.add_parser(m)
        for k in fields:a.add_argument("--"+k,required=True)
        if m=="acquire":a.add_argument("--shard",required=True,type=int)
    a=vars(p.parse_args());m=a.pop("mode")
    if m=="acquire":acquire(**a,nshards=6,year=YEAR)
    else:globals()[m](**a)
