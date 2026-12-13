"""V0.47: weather acquisition on a complete, outcome-blind calendar.
Separate exposure support from weather-report availability. Reuse frozen
2024 models and V0.44 cutoff; no fitting or fog-map release.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.support_replay import check_scaler
from scripts.weather_only_transfer import load,REQ,predict,SETS
from scripts.geographic_augmentation import combine
from scripts.environmental_support_audit import station_blocks
from scripts.satellite_subgrid_audit import solar_regime
from kiri.environmental_support import fit_scaler,embed,block_distances,thresholds
from kiri.exposure_bounds import summarize_stations,summarize,rank_rho
KEYS=["STATION","slot"]
GEOM=["LATITUDE","LONGITUDE","ELEVATION"]
YEAR=2020

def frame(plan):
    if plan["year"]!=YEAR:raise ValueError("wrong calendar")
    d=pd.DataFrame(plan["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    slots=pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True))
    if len(slots)!=192 or slots.has_duplicates or not (slots.year==YEAR).all():raise ValueError("wrong frozen calendar")
    slots=slots[slots.day==1]
    if len(slots)!=48 or len(d)!=241 or d.STATION.duplicated().any():raise ValueError("wrong fixed sample")
    q=d[["STATION",*GEOM,"block"]].merge(pd.DataFrame({"slot":slots}),how="cross")
    if not np.isfinite(q[GEOM].to_numpy(float)).all():raise ValueError("missing metadata geometry")
    q["planned_regime"]=solar_regime(q);q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    # No observed outcome is read at plan/acquisition time.
    q["fog"]=np.nan
    return q

def plan(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=frame(json.loads((pathlib.Path(root)/"plan.json").read_text()))
    q.to_csv(out/"weather_requests.csv.gz",index=False)
    r=dict(status="outcome_blind_weather_request_plan",stations=int(q.STATION.nunique()),slots=int(q.slot.nunique()),
        rows=len(q),night_rows=int(q.planned_regime.eq("night").sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any():raise ValueError("duplicate station slot")
    return d

def label_merge(f,obs):
    cols=KEYS+GEOM+["fog","illumination"]
    obs=obs[cols].rename(columns={k:k+"_obs" for k in GEOM+["fog","illumination"]})
    q=f.merge(obs,on=KEYS,how="left",validate="one_to_one")
    # Metadata/report mismatch is unresolved, not a negative label.
    ok=q.illumination_obs.eq(q.planned_regime)&q.fog_obs.isin([0,1])
    ok &= (q.LATITUDE-q.LATITUDE_obs).abs().le(.03)&(q.LONGITUDE-q.LONGITUDE_obs).abs().le(.03)&(q.ELEVATION-q.ELEVATION_obs).abs().le(100)
    q["fog"]=q.fog_obs.where(ok)
    q["label_known"]=q.fog.notna()
    return q.drop(columns=[k+"_obs" for k in GEOM+["fog","illumination"]])

def compare_support(q,cut):
    # Same predictions, same station/calendar denominator; only availability
    # mask differs. This isolates the cost of label-conditioned acquisition.
    full=q[KEYS+["fog","p","distance"]].copy()
    full["supported"]=full.p.notna()&full.distance.le(cut)
    masked=full.copy()
    masked["p"]=masked.p.where(masked.fog.notna())
    masked["supported"]=masked.supported&masked.p.notna()
    s=summarize_stations(full);t=summarize_stations(masked)
    a=s.merge(t,on="STATION",validate="one_to_one",suffixes=("_full","_masked"))
    if not a.n_full.eq(a.n_masked).all() or not (a.n_supported_full>=a.n_supported_masked).all():raise ValueError("denominator identity")
    if not ((a.score_lower_full>=a.score_lower_masked-1e-12)&(a.score_upper_full<=a.score_upper_masked+1e-12)).all():raise ValueError("bounds must nest")
    extra=dict(stations_with_new_supported_slots=int((a.n_supported_full>a.n_supported_masked).sum()),
        recovered_supported_slots=int((a.n_supported_full-a.n_supported_masked).sum()),
        mean_station_bound_width_reduction=float((a.unresolved_fraction_masked-a.unresolved_fraction_full).mean()))
    # 48 fixed times give fewer than 30 night slots per station; explicit
    # descriptive >=8 common-label sensitivity, not the V0.46 validation gate.
    good=a.n_common_full.ge(8)
    extra["descriptive_common_slots_ge8_stations"]=int(good.sum())
    extra["descriptive_common_slots_ge8_rho"]=rank_rho(a.loc[good,"common_predicted_mean_full"],a.loc[good,"common_observed_mean_full"])
    return dict(full=summarize(s),label_conditioned=summarize(t),difference=extra),a,full

def evaluate(calendar,requests,surface,regional,globaltrain,trainplan,parent,support,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    calendar=pathlib.Path(calendar);parent=pathlib.Path(parent);support=pathlib.Path(support)
    f=frame(json.loads((calendar/"plan.json").read_text()))
    r=read(requests)
    check=f[KEYS+GEOM+["planned_regime"]].merge(r[KEYS+GEOM+["planned_regime"]],on=KEYS,validate="one_to_one",suffixes=("","_r"))
    if len(check)!=len(f) or len(r)!=len(f) or not r.fog.isna().all():raise ValueError("request frame mismatch")
    for k in GEOM+["planned_regime"]:
        if not check[k].eq(check[k+"_r"]).all():raise ValueError("changed request "+k)
    d=read(surface)
    if not d.fog.isna().all():raise ValueError("weather stage used labels")
    check=d[KEYS+GEOM].merge(f[KEYS+GEOM],on=KEYS,how="left",validate="one_to_one",suffixes=("","_f"))
    for k in GEOM:
        if not np.allclose(check[k],check[k+"_f"],rtol=0,atol=1e-9):raise ValueError("changed weather coordinate")
    for k in set(sum(SETS.values(),[])):d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    te=station_blocks(d[d.planned_regime.eq("night")].dropna(subset=REQ).copy())
    a,g=load(regional,2024),load(globaltrain,2024)
    ids={str(x["id"]) for x in json.loads(pathlib.Path(trainplan).read_text())["sites"]}
    _,_,combined,_=combine(a,g[~g.STATION.isin(ids)].copy());combined=station_blocks(combined)
    if set(f.STATION)&(set(combined.STATION)|ids):raise ValueError("fit station overlap")
    ref=json.loads((support/"summary.json").read_text())
    bundle=joblib.load(parent/"models.joblib")
    # Station-block replay must use the original whole-panel station median,
    # not median over sampled replay rows. Use the full old table for blocks.
    allold=station_blocks(read(parent/"predictions.csv.gz"))
    old=allold[allold.diagnostic_regime.eq("night")].sort_values(KEYS).iloc[::97].copy()
    distances=read_support(support/"row_support.csv.gz")
    f=label_merge(f[f.planned_regime.eq("night")].copy(),read(calendar/"scheduled.csv.gz"))
    report=dict(status="full_planned_weather_exposure_support_not_climatology",planned_rows=len(r),
        planned_night_rows=len(f),weather_rows=len(d),weather_supported_night_rows=len(te),
        nominal_night_known_labels=int(f.fog.notna().sum()),models={})
    tables=[];predictions=[]
    for scope,src in [("regional",combined[combined.training_source.eq("regional")]),("augmented",combined)]:
        frozen=ref["regimes"]["night"][scope];tr=src[src.nominal_illumination.eq("night")&src.split.eq("train")].dropna(subset=REQ)
        ca=src[src.nominal_illumination.eq("night")&src.split.eq("cal")].dropna(subset=REQ)
        if len(tr)!=frozen["train_rows"] or len(ca)!=frozen["calibration_rows"]:raise ValueError("frozen training count mismatch")
        pars=frozen["scaler"]
        print(json.dumps(dict(status="scaler_replay",scope=scope,**check_scaler(fit_scaler(tr),pars))),flush=True)
        x=embed(tr,pars);cuts=thresholds(block_distances(x,tr.support_block,embed(ca,pars),ca.support_block))
        if not all(np.isclose(cuts[k],frozen["thresholds"][k],rtol=1e-9,atol=1e-10) for k in cuts):raise ValueError("frozen cutoff mismatch")
        cuts=frozen["thresholds"]
        name=scope+"_hgb";obj=bundle["models"]["night"][name]
        if not np.allclose(predict(obj,old),old["p_"+name],rtol=1e-8,atol=1e-10):raise ValueError("model replay mismatch")
        dr=block_distances(x,tr.support_block,embed(old,pars),old.support_block)
        m=old[KEYS].merge(distances[distances.scope.eq(scope)&distances.diagnostic_regime.eq("night")][KEYS+["distance"]],on=KEYS,validate="one_to_one")
        if len(m)!=len(old) or not np.allclose(dr,m.distance,rtol=1e-8,atol=1e-10):raise ValueError("distance replay mismatch")
        q=te[KEYS].copy();q["p"]=predict(obj,te);q["distance"]=block_distances(x,tr.support_block,embed(te,pars),te.support_block)
        z=f.merge(q,on=KEYS,how="left",validate="one_to_one")
        result,table,full=compare_support(z,cuts["q95"])
        report["models"][name]=result;tables.append(table.assign(model=name))
        predictions.append(full.assign(model=name))
    pd.concat(tables,ignore_index=True).to_csv(out/"station_comparison.csv.gz",index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/"complete_night_scores.csv.gz",index=False)
    report["warning"]="Same 2020 calendar, first day of each month only; reused models and labels, engineering diagnostic. Metadata geometry, not continuous local observations. Missingness bounds condition on fixed supported scores, not true exposure confidence intervals. Full-frame weather does not establish labels or guarantee environmental support. No annual frequency or release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
def read_support(path):
    d=pd.read_csv(path,dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS+["scope"]).any():raise ValueError("duplicate support")
    return d

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan");a.add_argument("--calendar",required=True);a.add_argument("--out",required=True)
    a=sub.add_parser("evaluate")
    for k in ("calendar","requests","surface","regional","globaltrain","trainplan","parent","support","out"):a.add_argument("--"+k,required=True)
    a=p.parse_args()
    if a.mode=="plan":plan(a.calendar,a.out)
    else:evaluate(a.calendar,a.requests,a.surface,a.regional,a.globaltrain,a.trainplan,a.parent,a.support,a.out)
