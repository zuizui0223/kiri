"""V0.60: does modeled fog add spatial information beyond coarse climate?

Use V0.59 site targets and full outcome-blind V0.55 weather queries. No new
weather, no species data, no tuning. Previously inspected 2019 panel only.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.satellite_metrics import solar_elevation
from kiri.temporal_exposure import rho
from kiri.exposure_climate_cv import crossfit
KEYS=["STATION","slot"]
BASIC=["abs_lat","sin_lat","sin_lon","cos_lon","log_elev","t_mean","t_sd","d_mean","d_sd","wind_mean","wind_sd"]
RICH=BASIC+["t_q05","t_q95","d_q05","d_q95","wind_q90","d_le1","d_le2","d_le5","humid_calm","night_d_le2","day_d_le2"]
FOG=["log_baseline_frequency","log_temporal_frequency","log_temporal_onset","temporal_persistence"]
def read(path,cols=None):
    d=pd.read_csv(path,usecols=cols,dtype={"STATION":str},low_memory=False)
    if "slot" in d:d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def summarize_weather(f,w,year=2019,n_sites=520):
    if len(f)!=n_sites*1152 or f.duplicated(KEYS).any() or not f.slot.dt.year.eq(year).all() or "fog" in f:raise ValueError("wrong label-free plan")
    if w.duplicated(KEYS).any() or "fog" in w or not w.slot.dt.year.eq(year).all():raise ValueError("wrong weather rows")
    if not w[KEYS].merge(f[KEYS],on=KEYS,how="left",indicator=True,validate="one_to_one")._merge.eq("both").all():raise ValueError("unplanned weather")
    q=f[f.hour_in_window.ge(3)].merge(w,on=KEYS,how="left",validate="one_to_one")
    if len(q)!=n_sites*1080 or q.STATION.nunique()!=n_sites or q.groupby("STATION").size().ne(1080).any():raise ValueError("target calendar identity")
    if not np.isfinite(q[["t_K","depression_K","wind_ms"]].to_numpy(float)).all():raise ValueError("incomplete common climate frame")
    if q.groupby("STATION")[["LONGITUDE","LATITUDE","ELEVATION","zone","block"]].nunique().gt(1).any().any():raise ValueError("moving metadata")
    sun=solar_elevation(q.slot.dt,q.LONGITUDE,q.LATITUDE)
    q["night"]=sun<=-5;q["daylight"]=sun>=10
    # Include all scheduled hours, not only those with visibility reports.
    q["d_le1"]=q.depression_K.le(1).astype(float)
    q["d_le2"]=q.depression_K.le(2).astype(float)
    q["d_le5"]=q.depression_K.le(5).astype(float)
    q["humid_calm"]=(q.depression_K.le(2)&q.wind_ms.le(2)).astype(float)
    q["night_d_le2"]=q.d_le2.where(q.night)
    q["day_d_le2"]=q.d_le2.where(q.daylight)
    s=q.groupby("STATION",sort=True).agg(zone=("zone","first"),block=("block","first"),
        LATITUDE=("LATITUDE","first"),LONGITUDE=("LONGITUDE","first"),ELEVATION=("ELEVATION","first"),
        t_mean=("t_K","mean"),t_sd=("t_K","std"),d_mean=("depression_K","mean"),d_sd=("depression_K","std"),
        wind_mean=("wind_ms","mean"),wind_sd=("wind_ms","std"),
        t_q05=("t_K",lambda x:x.quantile(.05)),t_q95=("t_K",lambda x:x.quantile(.95)),
        d_q05=("depression_K",lambda x:x.quantile(.05)),d_q95=("depression_K",lambda x:x.quantile(.95)),
        wind_q90=("wind_ms",lambda x:x.quantile(.9)),d_le1=("d_le1","mean"),d_le2=("d_le2","mean"),d_le5=("d_le5","mean"),
        humid_calm=("humid_calm","mean"),night_d_le2=("night_d_le2","mean"),day_d_le2=("day_d_le2","mean"),
        n_night=("night","sum"),n_day=("daylight","sum")).reset_index()
    s["abs_lat"]=abs(s.LATITUDE);s["sin_lat"]=np.sin(np.deg2rad(s.LATITUDE))
    s["sin_lon"]=np.sin(np.deg2rad(s.LONGITUDE));s["cos_lon"]=np.cos(np.deg2rad(s.LONGITUDE))
    s["log_elev"]=np.log1p(np.maximum(0,s.ELEVATION))
    # No daylight/nighttime in a sampled polar calendar -> not applicable.
    # Retain explicit missing-regime indicators with zero placeholder only
    # for that conditional statistic, not as a dry/nonfog observation.
    for label in ("night","day"):
        v=label+"_d_le2"
        s[label+"_absent"]=s[v].isna().astype(float)
        s[v]=s[v].fillna(0.)
    return s

def run(plan,weather,exposure,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    exposure=pathlib.Path(exposure)
    j=json.loads((exposure/"summary.json").read_text())
    if j["status"]!="descriptive_site_temporal_exposure_audit":raise ValueError("wrong site parent")
    f=read(pathlib.Path(plan)/"queries.csv.gz")
    paths=sorted(pathlib.Path(weather).rglob("weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six weather shards required")
    w=pd.concat([read(p,KEYS+["t_K","depression_K","wind_ms"]) for p in paths],ignore_index=True)
    c=summarize_weather(f,w)
    s=read(exposure/"station_exposure.csv.gz")
    if len(s)!=520 or s.STATION.duplicated().any() or s.known.sum()!=171929 or s.observed_fog.sum()!=1314 or s.known_edges.sum()!=126117:raise ValueError("wrong site target")
    q=s.merge(c,on="STATION",validate="one_to_one")
    if len(q)!=520 or q.block.duplicated().any():raise ValueError("site/block identity")
    # All three modeled exposures use the full label-independent calendar.
    for dst,src in [("log_baseline_frequency","baseline_full_frequency"),
                    ("log_temporal_frequency","onset_only_full_frequency"),
                    ("log_temporal_onset","onset_only_full_onset_rate")]:
        if not q[src].between(0,1).all():raise ValueError("invalid exposure "+src)
        q[dst]=np.log1p(q[src]/.01)
    q["temporal_persistence"]=q.onset_only_full_persistence
    if not q.temporal_persistence.between(0,1).all():raise ValueError("invalid persistence")
    rich=RICH+["night_absent","day_absent"]
    models={"basic":BASIC,"rich":rich,"rich_baseline_fog":rich+[FOG[0]],
            "rich_temporal_fog":rich+[FOG[1]],"rich_all_temporal":rich+FOG[1:]}
    report=dict(status="descriptive_fog_information_beyond_climate",source_runs=[49047898112,49058917775],
        predictor_sets=models,groups={},feature_correlations={f:{g:rho(q[f],q[g]) for g in rich} for f in FOG})
    tables=[]
    for name,target,mask in [
        ("frequency_coverage_ge80","observed_frequency",q.label_coverage.ge(.8)),
        ("frequency_known_ge30","observed_frequency",q.known.ge(30)),
        ("onset_edges_ge30","observed_onset_rate",q.known_edges.ge(30)),
        ("persistence_ge10_starts_3_windows","observed_persistence",q.observed_previous_fog.ge(10)&q.positive_windows.ge(3))]:
        z=q[mask].copy()
        r,a=crossfit(z,target,models)
        report["groups"][name]=r
        if r["gate"]:
            a["target"]=a[target]
            a["evaluation_group"]=name
            tables.append(a[["STATION","zone","evaluation_group","target"]+[x for x in a if x.startswith("pred_")]])
    q[["STATION","zone","block","LATITUDE","LONGITUDE","ELEVATION"]+rich+FOG].to_csv(out/"site_predictors.csv.gz",index=False)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"out_of_zone_predictions.csv.gz",index=False)
    report["warning"]="Exploratory 2019 station comparison, using previously inspected labels for cross-fitted site regressions. No new independent-year validation. Fixed ridge alpha=10 on square-root observed rates, equal site weights, training-fold-only standardization and leave-entire-zone-out; not a universally optimal climate comparator. Rich climate includes near-saturation fractions and calm joint occurrence, computed from same full ERA5 calendar; no external annual bioclim data. Fog features are deterministic transformations of similar weather and may add useful nonlinear summary but not independent physical evidence. Observation rates conditional on reporting, full-score calendar differs when labels missing. Zone bootstrap of fixed OOF losses descriptive, overlapping training folds not independent. Persistence gate blocked if <30 sites/5 zones, no relaxing. No actual biological data, no causal fog effect or ecology-ready map."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("plan","weather","exposure","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.plan,a.weather,a.exposure,a.out)
