"""Separate relative cooling and dewpoint change before discordant fog.
Pre-event observed covariates: association/mechanism diagnostic, NOT forecast
validation (local station weather unavailable at arbitrary raster cells).
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.antecedent_thermo import oriented,rank_lower
from scripts.satellite_subgrid_audit import bootstrap_means
FIELDS=["t_K","td_K","depression_K","wind_ms"]
def summarize(q,variables):
    r=dict(events=len(q),pairs=int(q.pair_id.nunique()),days=int(q.day.nunique()),blocks=int(q.block.nunique()),features={})
    for key in variables:
        a=q.dropna(subset=[key]).copy()
        if not len(a):r["features"][key]=dict(events=0);continue
        a["score"]=rank_lower(a[key]);a["gain"]=a.score-.5
        g=a.groupby(["pair_id","block"],as_index=False).agg(score=("score","mean"),value=(key,"mean"))
        g["gain"]=g.score-.5
        r["features"][key]=dict(events=len(a),pairs=len(g),mean_oriented_difference=float(a[key].mean()),
          equal_pair_mean_difference=float(g.value.mean()),equal_pair_lower_concordance=float(g.score.mean()),
          event_lower_concordance=float(a.score.mean()),pair_weighted_block_gain=bootstrap_means(g,"gain","block"),
          event_weighted_day_gain=bootstrap_means(a,"gain","day"))
    return r
def run(pairroot,weatherroot,terrainroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(pathlib.Path(pairroot)/"aligned_station_pairs.csv.gz")
    if len(d)!=375373 or d.duplicated(["pair_id","slot"]).any():raise ValueError("wrong pinned pair table")
    for k in ("slot","time_a","time_b"):d[k]=pd.to_datetime(d[k],utc=True,errors="raise")
    if not d.slot.dt.year.eq(2021).all():raise ValueError("wrong year")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    parts=d.pair_id.str.split(":",expand=True)
    d["station_a"]=parts[0];d["station_b"]=parts[1]
    paths=sorted(pathlib.Path(weatherroot).rglob("weather.csv.gz"))
    if len(paths)!=4:raise ValueError("four weather shards required")
    w=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True)
    for k in ("slot","time"):w[k]=pd.to_datetime(w[k],utc=True,errors="raise")
    if w.duplicated(["STATION","slot"]).any():raise ValueError("duplicate weather")
    for side in ("a","b"):
        v=w[["STATION","slot","time"]+FIELDS].rename(columns={"STATION":"station_"+side,"time":"time_"+side,**{k:k+"_"+side for k in FIELDS}})
        d=d.merge(v,on=["station_"+side,"slot","time_"+side],how="left",validate="many_to_one")
    f=pd.read_csv(pathlib.Path(terrainroot)/"terrain_features.csv.gz",dtype={"STATION":str})
    if len(f)!=240 or f.STATION.duplicated().any():raise ValueError("wrong terrain table")
    for side in ("a","b"):
        v=f[["STATION","tpi_3000m","center_agreement"]].rename(columns={"STATION":"station_"+side,"tpi_3000m":"tpi_"+side,"center_agreement":"terrain_ok_"+side})
        d=d.merge(v,on="station_"+side,how="left",validate="many_to_one")
    q=d[d.known.eq(True)&d.discordant.eq(True)].copy()
    if len(q)!=2656 or not (q.fog_a.isin([0,1])&q.fog_b.isin([0,1])&q.fog_a.ne(q.fog_b)).all():raise ValueError("wrong discordant labels")
    cols=["pair_id","slot","time_a","time_b","fog_a","fog_b","known"]+[k+"_"+side for side in ("a","b") for k in FIELDS]
    for lag in (1,3):
        p=d[cols].copy();p["slot"]+=pd.Timedelta(hours=lag)
        p=p.rename(columns={k:k+f"_lag{lag}" for k in cols if k not in ("pair_id","slot")})
        q=q.merge(p,on=["pair_id","slot"],how="left",validate="one_to_one")
        # Both earlier reports must precede both current reports.
        latest=q[[f"time_a_lag{lag}",f"time_b_lag{lag}"]].max(axis=1)
        earliest=q[["time_a","time_b"]].min(axis=1)
        dt=(earliest-latest).dt.total_seconds()/60
        q[f"lag{lag}_time_ok"]=dt.between(lag*60-30,lag*60+30)
        q[f"lag{lag}_both_clear"]=q[f"lag{lag}_time_ok"]&q[f"known_lag{lag}"].eq(True)&q[f"fog_a_lag{lag}"].eq(0)&q[f"fog_b_lag{lag}"].eq(0)
    for k in FIELDS:
        q["current_"+k]=oriented(q[k+"_a"],q[k+"_b"],q.fog_a)
        q["lag1_"+k]=oriented(q[k+"_a_lag1"],q[k+"_b_lag1"],q.fog_a)
        q["change_"+k]=oriented(q[k+"_a_lag1"]-q[k+"_a_lag3"],q[k+"_b_lag1"]-q[k+"_b_lag3"],q.fog_a)
    q["tpi_oriented"]=oriented(q.tpi_a,q.tpi_b,q.fog_a)
    q["negative_change_td_K"]=-q.change_td_K
    q["wind_both_calm_lag1"]=q.wind_ms_a_lag1.le(2)&q.wind_ms_b_lag1.le(2)
    q["wind_known_lag1"]=q.wind_ms_a_lag1.notna()&q.wind_ms_b_lag1.notna()
    prior=q[q.lag1_both_clear].copy()
    change=prior[prior.lag3_both_clear].dropna(subset=["change_t_K","change_td_K","change_depression_K"]).copy()
    if not np.allclose(change.change_depression_K,change.change_t_K-change.change_td_K,atol=1e-8):raise ValueError("thermodynamic decomposition")
    # Exact observation timing and common thermodynamic support for contrasts.
    prior=prior.dropna(subset=["lag1_t_K","lag1_td_K","lag1_depression_K"])
    report=dict(status="observed_antecedent_pair_thermodynamics_exploratory",all_discordant=len(q),
      prior_both_clear=len(prior),two_lag_both_clear=len(change),groups={})
    for name,g,variables in [
        ("contemporaneous_descriptive",q,["current_t_K","current_td_K","current_depression_K","current_wind_ms"]),
        ("antecedent_clear",prior,["lag1_t_K","lag1_td_K","lag1_depression_K"]),
        ("antecedent_change_clear",change,["change_t_K","negative_change_td_K","change_depression_K"])]:
        report["groups"][name]={k:summarize(v,variables) for k,v in [("all",g),("night",g[g.illumination.eq("night")]),("day",g[g.illumination.eq("day")]),("heldout_night",g[g.illumination.eq("night")&g.heldout_block.eq(True)])]}
    z=prior[prior.wind_known_lag1&prior.terrain_ok_a.eq(True)&prior.terrain_ok_b.eq(True)].copy()
    z=z[z.illumination.eq("night")].copy()
    report["groups"]["night_terrain_wind_sensitivity"]={k:summarize(v,["tpi_oriented","lag1_depression_K"]) for k,v in [
        ("both_calm",z[z.wind_both_calm_lag1]),("not_both_calm",z[~z.wind_both_calm_lag1])]}
    q.to_csv(out/"discordant_antecedent_weather.csv.gz",index=False)
    report["primary"]="Lag-1 observed dewpoint depression ranking on nighttime discordance after both endpoints had known nonfog; no training. Cooling vs moistening decomposition from lag3 to lag1 on common clear-at-both-lags subset."
    report["warning"]="Previously inspected 2021 panel, no untouched validation. Local observed weather is not an available global raster predictor. Prior nonfog labels do not prove no droplets; temporal precedence does not prove causality. Wind/terrain strata descriptive; terrain ties use .1m in this sensitivity (not the 5m V0.32 primary). Equal-pair block and event-day intervals separate. Do not infer frequency or calibrated surface fog."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pairs","weather","terrain","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.pairs,a.weather,a.terrain,a.out)
