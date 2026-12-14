"""ML-v0.12: global 2019 source for fixed spatial-exposure transfer to 2018.

No new event fitting. Source station/time geometry chosen before labels.
Use the V0.11 feature sets and ridge unchanged; test disjoint 2018 sites.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts.fresh_global_calendar import schedule,blocks,zones,outside
from scripts.satellite_subgrid_audit import solar_regime
from scripts.label_free_exposure import align_labels

KEYS=["STATION","slot"]
GEO=["LONGITUDE","LATITUDE","ELEVATION"]

def read(path,cols=None):
    d=pd.read_csv(path,usecols=cols,dtype={"STATION":str},low_memory=False)
    if "slot" in d:d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def sites(p,year):
    if p["year"]!=year:raise ValueError("wrong calendar year")
    d=pd.DataFrame(p["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    d=d[["STATION"]+GEO].copy()
    d.STATION=d.STATION.astype(str)
    if d.STATION.duplicated().any() or not np.isfinite(d[GEO].to_numpy(float)).all():raise ValueError("invalid sites")
    d["block"]=blocks(d.LONGITUDE,d.LATITUDE);d["zone"]=zones(d.LONGITUDE,d.LATITUDE)
    return d

def query_frame(p):
    s=sites(p,2019)
    if not pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).equals(schedule()):
        raise ValueError("unexpected source schedule")
    if s.block.duplicated().any():raise ValueError("duplicate source blocks")
    q=s.merge(pd.DataFrame({"slot":schedule()}),how="cross")
    q["nominal_illumination"]=solar_regime(q)
    q=q[q.nominal_illumination.eq("night")].copy()
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    return q.sort_values(KEYS).reset_index(drop=True)

def plan(source,target,regional,globaltrain,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(source)/"plan.json").read_text())
    if len(p["sites"])!=520:raise ValueError("wrong global source plan")
    t=sites(json.loads((pathlib.Path(target)/"plan.json").read_text()),2018)
    a=sites(json.loads(pathlib.Path(trainplan).read_text()),2024)
    obs=pd.concat([read(x,["STATION","LONGITUDE","LATITUDE"]) for x in (regional,globaltrain)],ignore_index=True)
    if not np.isfinite(obs[["LONGITUDE","LATITUDE"]].to_numpy(float)).all():raise ValueError("bad training geography")
    ids=set(t.STATION)|set(a.STATION)|set(obs.STATION)
    bb=set(t.block)|set(a.block)|set(blocks(obs.LONGITUDE,obs.LATITUDE))
    s=sites(p,2019)
    keep=s[~s.STATION.isin(ids)&~s.block.isin(bb)&outside(s.LONGITUDE,s.LATITUDE)]
    p["sites"]=[v for v in p["sites"] if str(v["id"]) in set(keep.STATION)]
    p["source_parent_run"]=49042745373
    p["target_parent_run"]=49047884070
    f=query_frame(p)
    (out/"plan.json").write_text(json.dumps(p,indent=2,allow_nan=False))
    # All weather slots are determined by metadata, not report availability.
    f.assign(fog=np.nan).to_csv(out/"queries.csv.gz",index=False)
    r=dict(status="global_source_metadata_night_plan",original_sites=520,planned_sites=len(keep),
        removed_sites=520-len(keep),zones=int(keep.zone.nunique()),night_slots=len(f),times=int(f.slot.nunique()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    if len(keep)<100 or keep.zone.nunique()<12:raise ValueError("source geography gate")

def evaluate(parent,planroot,source,sourceweather,target,targetsites,out):
    import scipy,sklearn,xgboost as xgb,joblib
    from scripts.physics_ml_residual import prepare,supported,predict_all
    from scripts.weather_only_transfer import SETS as WEATHER_SETS
    from scripts.physics_ml_exposure_increment import summarize,eligible,evaluate as compare,SETS,enough,fit,metrics,gain
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);source=pathlib.Path(source);target=pathlib.Path(target)
    spec=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or spec["versions"]!=versions:
        raise ValueError("frozen model provenance")
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    old=json.loads((source/"plan.json").read_text())
    if old["year"]!=2019 or not set(str(v["id"]) for v in p["sites"])<=set(str(v["id"]) for v in old["sites"]):raise ValueError("source plan mismatch")
    f=query_frame(p)
    w=read(pathlib.Path(sourceweather)/"surface_route_pairs.csv.gz")
    if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("non-label-free weather")
    chk=w[KEYS+GEO].merge(f[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(chk[k],chk[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("source geometry mismatch")
    for k in set(sum(WEATHER_SETS.values(),[])):
        w[k]=pd.to_numeric(w[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d=supported(prepare(w.drop(columns="fog")))
    if not len(d):raise ValueError("no supported weather")
    bundle=joblib.load(parent/"models.joblib")["night"]["augmented"]
    for k,v in predict_all(bundle,d).items():d["p_"+k]=v
    # Only after scoring read archived actual visibility reports.
    full=f.merge(d[KEYS+["p_hgb","p_physics_calibrated"]],on=KEYS,how="left",validate="one_to_one")
    full=align_labels(full,source)
    x=summarize(full,w,2019)
    z=read(pathlib.Path(targetsites)/"site_predictors.csv.gz")
    y=z[z.year.eq(2018)].copy()
    if len(y)!=357 or int(y.known_n.sum())!=13908 or int(y.observed_fog.sum())!=205:
        raise ValueError("V0.11 target site replay")
    # Verify the exact target plan/score identity before comparing.
    tp=json.loads((target/"summary.json").read_text())
    if tp["status"]!="frozen_2018_night_transfer" or tp["planned_slots"]!=30960:
        raise ValueError("wrong target archive")
    if set(x.STATION)&set(y.STATION) or set(x.block)&set(y.block):raise ValueError("source target leakage")
    tr=eligible(x)
    report=dict(status="retrospective_global_spatial_transfer_2019_to_2018",
        source_run=49042745373,target_run=49047884070,feature_run=49064881154,
        source_planned_sites=len(x),source_planned_slots=len(full),
        source_known=int(full.fog.notna().sum()),source_fog=int(full.fog.sum()),
        source_score_rows=len(d),source_eligible=len(tr),source_zones=int(tr.zone.nunique()),groups={},
        warning="Both years previously inspected for event skill; new global spatial transfer diagnostic. No target-year fitting or tuning. Full calendar score means vs matched observed report rates; no annual or fine-grid release.")
    rows=[]
    for name,te in [("coverage_ge80",eligible(y,True)),("known_ge30",eligible(y))]:
        r,a=compare(tr,te,"transfer")
        report["groups"][name]=r
        if r["gate"]:rows.append(a.assign(group=name))
        print(json.dumps(dict(group=name,**r),allow_nan=False),flush=True)
        # Geographic extrapolation sensitivity: exclude every target zone
        # from source training for that zone, retaining identical target rows.
        key=name+"_exclude_target_zone"
        q=te.copy()
        rec=dict(gate=False,source_sites=len(tr),test_sites=len(q),test_zones=int(q.zone.nunique()))
        if enough(tr) and enough(q):
            for k in ["constant"]+list(SETS):q["pred_"+k]=np.nan
            good=True
            for zone in sorted(q.zone.unique()):
                a=tr[~tr.zone.eq(zone)];b=q.zone.eq(zone)
                if not enough(a):good=False;break
                q.loc[b,"pred_constant"]=a.observed_rate.mean()
                for k,fs in SETS.items():q.loc[b,"pred_"+k]=fit(a,q.loc[b],fs)
            if good:
                rec["gate"]=True
                rec["models"]={k:metrics(q.observed_rate,q["pred_"+k]) for k in ["constant"]+list(SETS)}
                rec["contrasts"]={a+"__"+b:gain(q,"pred_"+a,"pred_"+b) for a,b in [
                    ("rich","rich_profile"),("rich","rich_fog"),("rich_profile","rich_profile_fog")]}
                rows.append(q.assign(group=key))
        report["groups"][key]=rec
        print(json.dumps(dict(group=key,**rec),allow_nan=False),flush=True)
    x.to_csv(out/"source_site_predictors.csv.gz",index=False)
    full[KEYS+GEO+["fog","p_hgb","p_physics_calibrated"]].to_csv(out/"source_calendar_predictions.csv.gz",index=False)
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"transfer_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,keys in [("plan",["source","target","regional","globaltrain","trainplan","out"]),
                      ("evaluate",["parent","planroot","source","sourceweather","target","targetsites","out"])]:
        a=sub.add_parser(mode)
        for k in keys:a.add_argument("--"+k,required=True)
    a=p.parse_args();kw=vars(a);mode=kw.pop("mode");{"plan":plan,"evaluate":evaluate}[mode](**kw)
