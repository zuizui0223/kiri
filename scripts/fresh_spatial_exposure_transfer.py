"""V0.61 independent 2017 spatial exposure transfer using archived data."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.temporal_exposure import expected_flows,rate_metrics
from kiri.exposure_climate_transfer import transfer
from scripts.station_temporal_exposure import aggregate,summarize,repeatability
from scripts.exposure_beyond_climate import read,summarize_weather,BASIC,RICH,FOG
KEYS=["STATION","slot"]

def prepare(parent,plan):
    f=read(plan/"queries.csv.gz")
    s=json.loads((parent/"summary.json").read_text())
    if s["status"]!="fresh_2017_frozen_onset_transfer" or s["planned_stations"]!=412 or s["feature_fraction"]!=1:raise ValueError("wrong frozen 2017 parent")
    d=read(parent/"predictions.csv.gz")
    if len(d)!=444960 or d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2017).all() or not d.fog.dropna().isin([0,1]).all():raise ValueError("2017 prediction keys")
    if int(d.fog.notna().sum())!=146477 or int(d.fog.eq(1).sum())!=1406:raise ValueError("label denominator")
    a=f[f.hour_in_window.ge(3)][KEYS+["window","hour_in_window","block","elev_class"]]
    z=a.merge(d,on=KEYS,validate="one_to_one",suffixes=("_plan",""))
    if len(z)!=len(d) or len(z)!=len(a):raise ValueError("calendar identity")
    for k in ("window","block","elev_class"):
        if not z[k].eq(z[k+"_plan"]).all():raise ValueError("changed metadata "+k)
    z=z.rename(columns={"elev_class":"elevation_band"}).sort_values(KEYS).reset_index(drop=True)
    if z.groupby(["STATION","window"]).size().ne(45).any() or z.STATION.nunique()!=412:raise ValueError("incomplete hourly lattice")
    z["half"]=np.where(z.window.str[-2:].eq("03"),"first","second")
    if z.groupby(["STATION","half"]).size().ne(540).any():raise ValueError("wrong fixed halves")
    g=z.groupby(["STATION","window"],sort=False)
    z["linked"]=(z.slot-g.slot.shift()).eq(pd.Timedelta(hours=1))
    if not z.linked.eq(z.hours_since_reset.gt(0)).all():raise ValueError("reset mismatch")
    z["previous_y"]=g.fog.shift()
    k=z.linked&z.fog.isin([0,1])&z.lag1.isin([0,1])&z.previous_y.isin([0,1])
    if not z.loc[k,"lag1"].eq(z.loc[k,"previous_y"]).all():raise ValueError("edge label replay")
    z["known_edge"]=k
    z["y_onset"]=np.where(k,(1-z.previous_y)*z.fog,np.nan)
    z["y_retained"]=np.where(k,z.previous_y*z.fog,np.nan)
    z["y_previous"]=z.previous_y.where(k)
    for name,hazard in [("raw","q01"),("onset_only","q01_corrected")]:
        a=g[name].shift();m=z.linked
        on,ret=expected_flows(a[m],z.loc[m,name],z.loc[m,hazard],z.loc[m,"q11"])
        z[name+"_previous"]=a.where(m)
        z[name+"_onset"]=np.nan;z[name+"_retained"]=np.nan
        z.loc[m,name+"_onset"]=on;z.loc[m,name+"_retained"]=ret
    return f,z

def attach_fog(q):
    for dst,src in [("log_baseline_frequency","baseline_full_frequency"),
                    ("log_temporal_frequency","onset_only_full_frequency"),
                    ("log_temporal_onset","onset_only_full_onset_rate")]:
        if not q[src].between(0,1).all():raise ValueError("invalid probability "+src)
        q[dst]=np.log1p(q[src]/.01)
    q["temporal_persistence"]=q.onset_only_full_persistence
    if not q.temporal_persistence.between(0,1).all():raise ValueError("invalid persistence")
    return q

def target_specs(q):
    return [
        ("frequency_coverage_ge80","observed_frequency",q.label_coverage.ge(.8)),
        ("frequency_known_ge30","observed_frequency",q.known.ge(30)),
        ("onset_edges_ge30","observed_onset_rate",q.known_edges.ge(30)),
        ("persistence_ge10_starts_3_windows","observed_persistence",q.observed_previous_fog.ge(10)&q.positive_windows.ge(3))]

def run(parent,plan,weather,source_exposure,source_climate,out):
    parent=pathlib.Path(parent);plan=pathlib.Path(plan);out=pathlib.Path(out)
    source_exposure=pathlib.Path(source_exposure);source_climate=pathlib.Path(source_climate)
    out.mkdir(parents=True,exist_ok=True)
    f,z=prepare(parent,plan)
    site=aggregate(z,["STATION","elevation_band"])
    half=aggregate(z,["STATION","half"])
    paths=sorted(pathlib.Path(weather).rglob("weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six 2017 weather shards")
    w=pd.concat([read(p,KEYS+["t_K","depression_K","wind_ms"]) for p in paths],ignore_index=True)
    climate=summarize_weather(f,w,year=2017,n_sites=412)
    test=attach_fog(site.merge(climate,on="STATION",validate="one_to_one"))
    if len(test)!=412 or test.block.duplicated().any():raise ValueError("2017 station geometry")
    s0=json.loads((source_exposure/"summary.json").read_text())
    r0=json.loads((source_climate/"summary.json").read_text())
    if s0["status"]!="descriptive_site_temporal_exposure_audit" or r0["status"]!="descriptive_fog_information_beyond_climate":raise ValueError("wrong 2019 parents")
    a=read(source_exposure/"station_exposure.csv.gz")
    c=read(source_climate/"site_predictors.csv.gz")
    train=a.merge(c,on="STATION",validate="one_to_one")
    if len(train)!=520 or int(train.known.sum())!=171929 or set(train.STATION)&set(test.STATION) or set(train.block)&set(test.block):raise ValueError("source/target overlap")
    rich=RICH+["night_absent","day_absent"]
    models={"basic":BASIC,"rich":rich,"rich_baseline_fog":rich+[FOG[0]],"rich_temporal_fog":rich+[FOG[1]],"rich_all_temporal":rich+FOG[1:]}
    if models!=r0["predictor_sets"]:raise ValueError("V0.60 predictor sets changed")
    report=dict(status="cross_year_2017_spatial_exposure_transfer",source_runs=[49058917775,49059339549,49058648262],
                direct_site_audit=summarize(site),elevation={k:summarize(g) for k,g in site.groupby("elevation_band")},
                paired_calendar_halves=repeatability(half),predictor_sets=models,transfer={})
    tables=[]
    for (name,target,mask),(n0,t0,m0) in zip(target_specs(test),target_specs(train)):
        if (name,target)!=(n0,t0):raise ValueError("target mismatch")
        a=train[m0].copy();b=test[mask].copy()
        r={}
        for mode,exclude in [("new_year_and_blocks",False),("new_year_blocks_and_zone",True)]:
            v,q=transfer(a,b,target,models,exclude)
            r[mode]=v
            if v["gate"]:
                q["target"]=q[target];q["evaluation_group"]=name;q["mode"]=mode
                tables.append(q[["STATION","zone","evaluation_group","mode","target"]+[k for k in q if k.startswith("pred_")]])
        report["transfer"][name]=r
    site.to_csv(out/"station_exposure_2017.csv.gz",index=False)
    half.to_csv(out/"station_calendar_halves_2017.csv.gz",index=False)
    test[["STATION","zone","block","LATITUDE","LONGITUDE","ELEVATION"]+rich+FOG].to_csv(out/"site_predictors_2017.csv.gz",index=False)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"transferred_site_predictions.csv.gz",index=False)
    report["warning"]="2017 station IDs and 2-degree blocks disjoint from 2019 V0.60 source. 2017 V0.58 event outcomes already inspected, but new spatial target; no 2017 fit, model choice or hyperparameter tuning. Same V0.60 fixed ridge and predictor sets, trained only on 2019 observed-rate sites, tested on fixed 2017 eligibility gates. Excluding target zone is a sensitivity. Direct score audit compares same known hours and edges; full calendar features may differ from conditional observed rates. Selection by label availability and positive starts affects population. Source/target are sparse fixed sampled periods, not annual climatology or causal biological response. No ecological layer release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","plan","weather","source-exposure","source-climate","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.parent,a.plan,a.weather,a.source_exposure,a.source_climate,a.out)
