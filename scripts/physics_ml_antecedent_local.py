"""ML-v0.9: local antecedent-information diagnostic, not a raster predictor.

Fit antisymmetric pair scores on non-heldout 2021 blocks/dates only.
Use the previously inspected strict challenge as a different geographic panel.
No current observed weather or outcome-oriented input to any fitted score.
"""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scripts.co_cell_antecedent_weather import one
from scripts.satellite_station_panel import heldout
from scripts.satellite_subgrid_audit import bootstrap_means
from scripts.physics_ml_local_challenge import report_pairs
from scripts.fresh_global_calendar import blocks

KEYS=["STATION","slot"]
F=["t_K","td_K","depression_K"]
PREDICTORS={"elevation":["dz"],"depression":["dD"],"temperature_depression":["dT","dD"],
    "dynamic":["dT","dD","dCooling","dMoistening"]}
BASE=["elevation","depression","temperature_depression"]
OLD=["p_ml_physics_calibrated","p_ml_logistic","p_ml_hgb","p_ml_half_hgb","p_ml_xgb_offset","p_satellite"]

def read(path,times=("slot",)):
    d=pd.read_csv(path,dtype={"STATION":str,"station_a":str,"station_b":str,
        "pos_station":str,"neg_station":str},low_memory=False)
    for k in times:d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    return d

def fit_score(d,features):
    """No intercept: endpoint reversal negates the margin.
    RMS scaling (no centering) and equal total weight per station pair.
    """
    x=d[features].to_numpy(float);y=d.y.to_numpy(int)
    if not np.isfinite(x).all() or set(y)!={0,1}:raise ValueError("invalid fit rows")
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.1)
    n=d.groupby("pair_id").y.transform("size").to_numpy(float)
    w=1/n;w=w/w.mean()
    model=LogisticRegression(C=.5,fit_intercept=False,max_iter=1000)
    model.fit(x/scale,y,sample_weight=w)
    return dict(features=features,scale=scale.tolist(),coef=model.coef_[0].tolist())

def margin(d,m):
    return (d[m["features"]].to_numpy(float)/np.asarray(m["scale"]))@np.asarray(m["coef"])

def ranking(m,y):
    m,y=np.asarray(m,float),np.asarray(y,int)
    if not np.isfinite(m).all() or not np.isin(y,[0,1]).all():raise ValueError("invalid rank inputs")
    return np.where(abs(m)<=1e-12,.5,((m>0)==(y==1)).astype(float))

def support(d):
    return dict(events=len(d),pairs=int(d.pair_id.nunique()),days=int(d.day.nunique()),
        blocks=int(d.block.nunique()),fog_a=int(d.y.eq(1).sum()),fog_b=int(d.y.eq(0).sum()))

def enough(d):
    s=support(d)
    return s["events"]>=30 and s["pairs"]>=10 and s["days"]>=10 and min(s["fog_a"],s["fog_b"])>=10

def broad_panel(path):
    d=read(path)
    if len(d)!=2656 or d.duplicated(["pair_id","slot"]).any() or not d.slot.dt.year.eq(2021).all():
        raise ValueError("wrong V0.34 event archive")
    if not (d.fog_a.isin([0,1])&d.fog_b.isin([0,1])&d.fog_a.ne(d.fog_b)).all():
        raise ValueError("wrong discordant labels")
    d=d[d.illumination.eq("night")].copy()
    d["y"]=d.fog_a.astype(int);d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d["block"]=d.block.astype(str)
    # Raw A-B differences, never fog-minus-nonfog oriented features.
    d["dz"]=d.ELEVATION_a-d.ELEVATION_b
    for k,name in [("t_K","dT"),("td_K","dTd"),("depression_K","dD")]:
        d[name]=d[k+"_a_lag1"]-d[k+"_b_lag1"]
    d["dCooling"]=(d.t_K_a_lag1-d.t_K_a_lag3)-(d.t_K_b_lag1-d.t_K_b_lag3)
    d["dMoistening"]=(d.td_K_a_lag1-d.td_K_a_lag3)-(d.td_K_b_lag1-d.td_K_b_lag3)
    d["lag1_ok"]=d.lag1_both_clear.eq(True)
    d["lag3_ok"]=d.lag3_both_clear.eq(True)
    return d

def strict_pairs(path):
    d=read(path)
    d=d[d.scope.eq("regional")&d.regime.eq("night")&d.lag_min.le(10)&
        d.distance_km.ge(.5)&d.pixel_relation.eq("different")].copy()
    if len(d)!=103 or d.duplicated(["slot","cell_lat","cell_lon","pos_station","neg_station"]).any():
        raise ValueError("strict challenge support mismatch")
    # Canonical orientation is independent of outcome.
    d["station_a"]=np.where(d.pos_station<d.neg_station,d.pos_station,d.neg_station)
    d["station_b"]=np.where(d.pos_station<d.neg_station,d.neg_station,d.pos_station)
    d["y"]=d.station_a.eq(d.pos_station).astype(int)
    d["pair_id"]=d.station_a+":"+d.station_b
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d["block"]=blocks(((d.cell_lon+180)%360)-180,d.cell_lat)
    return d

def exact_weather(need,archive):
    """Reuse existing exact report weather; request missing report keys only."""
    fields=KEYS+["time","REPORT_TYPE"]
    if need.duplicated(KEYS).any():raise ValueError("duplicate requests")
    paths=sorted(pathlib.Path(archive).rglob("weather.csv.gz"))
    if len(paths)!=4:raise ValueError("four archived weather shards required")
    parts=[]
    for path in paths:
        a=read(path,("slot","time"))
        q=need[fields].merge(a[fields+F],on=fields,how="inner",validate="one_to_one")
        parts.append(q)
    found=pd.concat(parts,ignore_index=True)
    if found.duplicated(KEYS).any():raise ValueError("duplicate archived matches")
    # Reuse exact rows even if meteorological fields are missing; no
    # availability-driven retry or replacement of a recorded unknown value.
    remain=need.merge(found[KEYS].assign(_seen=True),on=KEYS,how="left",validate="one_to_one")
    remain=remain[remain._seen.isna()].drop(columns=["_seen"])
    ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(one,key,q):key for key,q in remain.groupby("source_key")}
        for task in concurrent.futures.as_completed(tasks):
            key=tasks[task]
            try:
                q,r=task.result();parts.append(q[fields+F]);ledger.append(r)
            except Exception as e:ledger.append(dict(status="failed",key=key,error=repr(e)))
    w=pd.concat(parts,ignore_index=True)
    if w.duplicated(KEYS).any():raise ValueError("duplicate weather rows")
    return w,dict(requested=len(need),reused=len(found),new_requested=len(remain),
        matched=len(w),new_source_ledger=ledger)

def strict_weather(p,obsroot,archive):
    obsroot=pathlib.Path(obsroot)
    info=json.loads((obsroot/"summary.json").read_text())
    if info["year"]!=2021 or info["planned_sites"]!=113:raise ValueError("wrong original observation archive")
    h=read(obsroot/"hourly_observations.csv.gz",("slot","time"))
    if h.duplicated(KEYS).any() or not h.slot.dt.year.eq(2021).all():raise ValueError("bad hourly rows")
    cur=pd.concat([p[["slot","pos_station"]].rename(columns={"pos_station":"STATION"}).assign(expected=1),
                   p[["slot","neg_station"]].rename(columns={"neg_station":"STATION"}).assign(expected=0)]).drop_duplicates()
    if cur.duplicated(KEYS).any():raise ValueError("conflicting current labels")
    chk=cur.merge(h[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one")
    if not chk.fog.eq(chk.expected).all():raise ValueError("current label replay failed")
    requests=pd.concat([cur[KEYS].assign(slot=lambda d:d.slot-pd.Timedelta(hours=lag)) for lag in (1,3)]).drop_duplicates()
    need=requests.merge(h,on=KEYS,how="inner",validate="one_to_one")
    # Queries include all available prior reports, without selecting fog or
    # cooling magnitude. Archived report geometry and labels are fixed.
    w,ledger=exact_weather(need,archive)
    hist=need.merge(w,on=KEYS+["time","REPORT_TYPE"],how="left",validate="one_to_one")
    d=p.copy()
    fields=["time","fog","LATITUDE","LONGITUDE","ELEVATION"]
    for side in ("a","b"):
        station="station_"+side
        v=h[KEYS+fields].rename(columns={"STATION":station,**{k:k+"_"+side for k in fields}})
        d=d.merge(v,on=[station,"slot"],how="left",validate="many_to_one")
        for lag in (1,3):
            suffix="_"+side+"_lag"+str(lag)
            v=hist[KEYS+fields+F].copy()
            v.slot+=pd.Timedelta(hours=lag)
            v=v.rename(columns={"STATION":station,**{k:k+suffix for k in fields+F}})
            d=d.merge(v,on=[station,"slot"],how="left",validate="many_to_one")
    actual_lag=(d.time_a-d.time_b).abs().dt.total_seconds()/60
    if not np.allclose(actual_lag,d.lag_min,rtol=0,atol=1e-8):raise ValueError("actual timing replay failed")
    d["dz"]=d.ELEVATION_a-d.ELEVATION_b
    for lag in (1,3):
        s="_lag"+str(lag)
        earliest=d[["time_a","time_b"]].min(axis=1)
        latest=d[["time_a"+s,"time_b"+s]].max(axis=1)
        dt=(earliest-latest).dt.total_seconds()/60
        ok=dt.between(60*lag-30,60*lag+30)
        for side in ("a","b"):
            a="_"+side;b=a+s
            ok &= d["time"+b].notna()&d["fog"+b].eq(0)
            ok &= (d["LATITUDE"+a]-d["LATITUDE"+b]).abs().le(.001)
            ok &= ((d["LONGITUDE"+a]-d["LONGITUDE"+b]+180)%360-180).abs().le(.001)
            ok &= (d["ELEVATION"+a]-d["ELEVATION"+b]).abs().le(10)
        d["lag"+str(lag)+"_ok"]=ok
    for k,name in [("t_K","dT"),("td_K","dTd"),("depression_K","dD")]:
        d[name]=d[k+"_a_lag1"]-d[k+"_b_lag1"]
    d["dCooling"]=(d.t_K_a_lag1-d.t_K_a_lag3)-(d.t_K_b_lag1-d.t_K_b_lag3)
    d["dMoistening"]=(d.td_K_a_lag1-d.td_K_a_lag3)-(d.td_K_b_lag1-d.td_K_b_lag3)
    return d,ledger

def subset(d,two):
    keys=PREDICTORS["dynamic"]+["dz"] if two else PREDICTORS["temperature_depression"]+["dz"]
    q=d[d.lag1_ok&np.isfinite(d[keys]).all(axis=1)].copy()
    if two:q=q[q.lag3_ok].copy()
    if not np.allclose(q.dD,q.dT-q.dTd,rtol=0,atol=1e-8):raise ValueError("temperature identity")
    return q

def summaries(d,names):
    r=support(d)
    r["passes_gate"]=enough(d);r["scores"]={}
    if not len(d):return r
    for n in names:
        a=d[n+"_concordance"]
        g=d.assign(score=a).groupby(["pair_id","block"],as_index=False).score.mean()
        g["delta"]=g.score-.5
        r["scores"][n]=dict(event_concordance=float(a.mean()),equal_pair=float(g.score.mean()),
             block=bootstrap_means(g,"delta","block"))
    r["contrasts"]={}
    for a,b in [("depression","temperature_depression"),("temperature_depression","dynamic"),
                ("lower_elevation","lower_T")]:
        if a not in names or b not in names:continue
        g=d.assign(gain=d[b+"_concordance"]-d[a+"_concordance"]).groupby(["pair_id","block"],as_index=False).gain.mean()
        r["contrasts"][a+"__"+b]=dict(gain=float(g.gain.mean()),block=bootstrap_means(g,"gain","block"))
    # Within a repeated station pair, test whether the score changes with the
    # observed direction, rather than just encoding one fixed station.
    mixed=[g for _,g in d.groupby("pair_id") if g.y.nunique()==2]
    r["switching_pairs"]=len(mixed)
    r["switching_events"]=sum(len(g) for g in mixed)
    r["within_pair_auc"]={n:float(np.mean([roc_auc_score(g.y,g[n+"_margin"]) for g in mixed]))
        if mixed else None for n in names if n+"_margin" in d}
    return r

def predict(d,models):
    d=d.copy();names=[]
    for name,values in [("lower_elevation",-d.dz),("lower_T",-d.dT),("lower_D",-d.dD)]:
        d[name+"_margin"]=values;names.append(name)
    for name,m in models.items():d[name+"_margin"]=margin(d,m);names.append(name)
    for n in names:d[n+"_concordance"]=ranking(d[n+"_margin"],d.y)
    return d,names

def run(broad,local,obs,weather,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=strict_pairs(pathlib.Path(local)/"conditional_rank_pairs.csv.gz")
    q=broad_panel(pathlib.Path(broad)/"discordant_antecedent_weather.csv.gz")
    s,ledger=strict_weather(p,obs,weather)
    test_days=set(p.day)
    test_ids=set(p.station_a)|set(p.station_b)
    # Training excludes inherited heldout blocks, every strict challenge day
    # and every strict endpoint. Broad test uses heldout geography and reserved days.
    prior=q[~q.heldout_block.eq(True)&~q.day.isin(test_days)&
           ~q.station_a.isin(test_ids)&~q.station_b.isin(test_ids)].copy()
    held=q[q.heldout_block.eq(True)&q.day.isin(test_days)].copy()
    if set(prior.day)&set(held.day) or set(prior.block)&set(held.block):raise ValueError("broad split leakage")
    if (set(prior.station_a)|set(prior.station_b))&test_ids:raise ValueError("strict site leakage")
    report=dict(status="retrospective_local_antecedent_information",source_runs=[48979769011,49058320098,48978002447],
        original_strict_pairs=len(p),broad_night=len(q),weather=ledger,
        warning="Observed antecedent weather is not a deployable raster feature. Selected discordant pairs, no marginal AUC/Brier/prevalence. 2021 source and challenge previously inspected. Separate broad and strict panels may overlap each other, not training. Sparse support is blocked, not failure.",
        panels={})
    tables=[]
    for two in (False,True):
        key="two_lag" if two else "lag1"
        a,b,c=[subset(d,two) for d in (prior,held,s)]
        rec=dict(train=support(a),heldout=support(b),strict=support(c),fit_gate=enough(a),models={})
        report["panels"][key]=rec
        if enough(a):
            rec["models"]={n:fit_score(a,PREDICTORS[n]) for n in BASE+(["dynamic"] if two else [])}
        b,names=predict(b,rec["models"])
        c,names=predict(c,rec["models"])
        rec["broad_test"]=summaries(b,names)
        contrasts=[("p_ml_hgb","lower_T"),("p_ml_half_hgb","lower_T"),
                   ("p_ml_hgb","temperature_depression"),("p_ml_half_hgb","temperature_depression"),
                   ("depression","temperature_depression"),("temperature_depression","dynamic")]
        rec["strict_test"]=report_pairs(c,OLD+names,contrasts)
        rec["strict_test"]["passes_direction_gate"]=enough(c)
        tables.append(c.assign(panel=key))
        print(json.dumps(dict(panel=key,train=rec["train"],fit_gate=rec["fit_gate"],models=rec["models"],
            broad_test=rec["broad_test"],strict_test=rec["strict_test"]),allow_nan=False),flush=True)
    pd.concat(tables,ignore_index=True).to_csv(out/"strict_antecedent_pairs.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("broad","local","obs","weather","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
