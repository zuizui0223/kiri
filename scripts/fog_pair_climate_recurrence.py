"""V0.72 test whether frozen recurrent fog contrasts remain climate-comparable.

Repeat the exact V0.61 ERA5 weather calendar and V0.69 climate scale for
2018 and 2019. Never select, rematch or recalibrate the fog pairs.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.era5_transition_benchmark import acquire as acquire_weather
from scripts.exposure_beyond_climate import summarize_weather
from kiri.fresh_transition_calendar import calendar
from kiri.climate_fog_pair_capacity import GROUPS,CALIPERS,fit_scales,pair_geometry
KEYS=["STATION","slot"]
FIELDS=sorted({f for g in GROUPS.values() for f in g})
GEOM=["LATITUDE","LONGITUDE","ELEVATION","block","zone"]

def make_plan(s,year):
    if year not in YEARS:raise ValueError("fixed year")
    c=calendar().copy()
    c["slot"]=c.slot+pd.DateOffset(years=year-2017)
    if len(c)!=1152 or c.slot.duplicated().any() or not c.slot.dt.year.eq(year).all():raise ValueError("calendar drift")
    a=s.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"})
    if a.STATION.duplicated().any() or a.block.duplicated().any():raise ValueError("metadata identity")
    q=a[["STATION",*GEOM]].merge(c,how="cross")
    if q.duplicated(KEYS).any() or len(q)!=1152*len(a):raise ValueError("plan size")
    return q

def plan(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    if len(s)!=71 or len(q)!=70:raise ValueError("V0.71 denominator")
    for year in YEARS:
        dest=out/str(year);dest.mkdir(exist_ok=True)
        make_plan(s,year).to_csv(dest/"queries.csv.gz",index=False)
    print(json.dumps(dict(status="frozen_endpoint_label_free_climate_calendar",sites=len(s),years=list(YEARS),slots_per_year=1152)))

def load_weather(planroot,weather,s,year):
    f=pd.read_csv(pathlib.Path(planroot)/str(year)/"queries.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    f.slot=pd.to_datetime(f.slot,utc=True,errors="raise")
    expected=make_plan(s,year)
    check=f.merge(expected,on=KEYS,validate="one_to_one",suffixes=("","_expected"))
    if len(check)!=len(f) or len(f)!=len(expected):raise ValueError("calendar replay")
    for k in GEOM+["window","hour_in_window"]:
        if k in ("LATITUDE","LONGITUDE","ELEVATION"):
            ok=np.allclose(check[k],check[k+"_expected"],rtol=0,atol=1e-10)
        else:ok=check[k].astype(str).eq(check[k+"_expected"].astype(str)).all()
        if not ok:raise ValueError("calendar metadata "+k)
    paths=sorted(pathlib.Path(weather).glob(f"frozen-pair-climate-v072-{year}-*/weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six fixed weather shards required")
    w=pd.concat([pd.read_csv(p,usecols=KEYS+["t_K","depression_K","wind_ms"],dtype={"STATION":str}) for p in paths],ignore_index=True)
    w.slot=pd.to_datetime(w.slot,utc=True,errors="raise")
    if w.duplicated(KEYS).any() or not w.slot.dt.year.eq(year).all():raise ValueError("weather keys")
    if not w[KEYS].merge(f[KEYS],on=KEYS,how="left",indicator=True,validate="one_to_one")._merge.eq("both").all():raise ValueError("unplanned weather")
    z=f[f.hour_in_window.ge(3)].merge(w,on=KEYS,how="left",validate="one_to_one")
    z["finite"]=np.isfinite(z[["t_K","depression_K","wind_ms"]].to_numpy(float)).all(axis=1)
    n=z.groupby("STATION").finite.sum()
    if len(n)!=len(s) or (n>1080).any():raise ValueError("target denominator")
    good=n.index[n.eq(1080)]
    if len(good):
        c=summarize_weather(f[f.STATION.isin(good)],w[w.STATION.isin(good)],year=year,n_sites=len(good))
    else:c=pd.DataFrame(columns=["STATION",*GEOM,*FIELDS])
    return c,dict(planned_sites=len(s),complete_sites=len(good),planned_target_rows=len(z),finite_target_rows=int(z.finite.sum()),retrieved_rows=len(w))

def distances(c,scales,year):
    if len(c)<2:return pd.DataFrame(columns=["station_a","station_b","year","climate","km","height","same_zone",*GROUPS])
    c=c.sort_values("STATION").reset_index(drop=True)
    g=pair_geometry(c,scales)
    ids=c.STATION.to_numpy();i,j=g["i"],g["j"]
    return pd.DataFrame(dict(station_a=ids[i],station_b=ids[j],year=year,
      **{k:g[k] for k in ("climate","km","height","same_zone",*GROUPS)}))

def annotate(q,dist):
    a=q.merge(dist,on=["station_a","station_b","year"],how="left",validate="many_to_one")
    a["climate_available"]=a.climate.notna()
    a["climate_caliper_ok"]=False
    for name,spec in CALIPERS.items():
        m=a.caliper.eq(name)&a.climate_available
        ok=m&a.climate.le(spec["climate"])&a.km.le(spec["km"])&a.height.le(spec["height"])
        if spec["same_zone"]:ok&=a.same_zone.eq(True)
        a.loc[ok,"climate_caliper_ok"]=True
    return a

def summarize(q):
    rows={}
    for (c,m),v in q.groupby(["caliper","method"],sort=True):
        r=dict(selected=int(v[["station_a","station_b"]].drop_duplicates().shape[0]),years={})
        for year,g in v.groupby("year"):
            fog=g.full_gate.eq(True)
            match=g.climate_caliper_ok
            same=fog&(g.direction*g.full_delta>1e-12)
            gap=same&(g.full_delta.abs()>=.005)
            r["years"][str(year)]=dict(selected=len(g),climate_available=int(g.climate_available.sum()),climate_matched=int(match.sum()),
                fog_evaluable=int(fog.sum()),same_direction=int(same.sum()),climate_and_fog_evaluable=int((g.climate_available&fog).sum()),
                matched_and_same_direction=int((match&same).sum()),matched_and_gap_ge005=int((match&gap).sum()),
                median_climate_distance=float(g.climate.dropna().median()) if g.climate_available.any() else None,
                median_aligned_gap_among_matched=float((g.loc[match&fog,"direction"]*g.loc[match&fog,"full_delta"]).median()) if (match&fog).any() else None)
        def both(col):
            z=v.pivot(index=["station_a","station_b"],columns="year",values=col).reindex(columns=YEARS)
            return int(z.fillna(False).astype(bool).all(axis=1).sum())
        v=v.copy()
        v["same"]=v.full_gate.eq(True)&(v.direction*v.full_delta>1e-12)
        v["joint"]=v.climate_caliper_ok&v.same
        v["joint_gap"]=v.joint&v.full_delta.abs().ge(.005)
        v["joint_available"]=v.climate_available&v.full_gate.eq(True)
        r.update(both_years_climate_available=both("climate_available"),both_years_climate_matched=both("climate_caliper_ok"),
                 both_years_fog_evaluable=both("full_gate"),both_years_joint_evaluable=both("joint_available"),
                 both_years_same_direction=both("same"),both_years_matched_same_direction=both("joint"),
                 both_years_matched_gap_ge005=both("joint_gap"))
        rows[c+"__"+m]=r
    return rows

def run(root,planroot,weather,climate,recurrence,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    a=pd.read_csv(pathlib.Path(climate)/"site_predictors_2017.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    if len(a)!=412 or a.STATION.duplicated().any() or not set(s.id)<=set(a.STATION):raise ValueError("2017 scale frame")
    scales=fit_scales(a);old=a[a.STATION.isin(s.id)].copy()
    d0=distances(old,scales,2017)
    b=q.assign(year=2017).merge(d0,on=["station_a","station_b","year"],validate="many_to_one")
    if len(b)!=len(q):raise ValueError("baseline distance coverage")
    b=annotate(q.assign(year=2017),d0)
    if not b.climate_caliper_ok.all():raise ValueError("2017 caliper replay")
    r0=json.loads((pathlib.Path(recurrence)/"summary.json").read_text())
    if r0["status"]!="frozen_pair_multiyear_observed_fog_recurrence":raise ValueError("wrong recurrence")
    r=pd.read_csv(pathlib.Path(recurrence)/"pair_year_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    keys=["caliper","method","station_a","station_b","year"]
    exp=pd.concat([q.assign(year=year) for year in YEARS],ignore_index=True)
    ck=r.merge(exp[keys+["direction","sample_delta"]],on=keys,validate="one_to_one",suffixes=("","_frozen"))
    if len(ck)!=140 or len(r)!=len(ck) or not ck.direction.eq(ck.direction_frozen).all() or not np.allclose(ck.sample_delta,ck.sample_delta_frozen,rtol=0,atol=1e-12):raise ValueError("frozen recurrence keys")
    scores=[];climate_tables=[];support={}
    for year in YEARS:
        c,support[str(year)]=load_weather(planroot,weather,s,year)
        climate_tables.append(c.assign(year=year))
        z=annotate(r[r.year.eq(year)],distances(c,scales,year))
        scores.append(z)
    v=pd.concat(scores,ignore_index=True)
    olddist=b[["caliper","method","station_a","station_b","climate"]].rename(columns={"climate":"climate_2017"})
    v=v.merge(olddist,on=["caliper","method","station_a","station_b"],validate="many_to_one")
    v["climate_distance_change"]=v.climate-v.climate_2017
    v.to_csv(out/"pair_year_climate_recurrence.csv.gz",index=False)
    pd.concat([old.assign(year=2017),*climate_tables],ignore_index=True).to_csv(out/"site_year_climate.csv.gz",index=False)
    report=dict(status="fixed_pair_multiyear_climate_balance_and_fog_recurrence",source_runs=[49069648423,49060015645,49068361532],
        frozen_pairs=len(q),unique_pairs=p["unique_pairs"],sites=len(s),weather_support=support,groups=summarize(v))
    report["warning"]="Frozen V0.71 endpoints, 2017 discovery-only selection; no rematching on 2018/2019. Repeat 2017 V0.61 metadata and 1080 target-hour coarse ERA5 weather summaries, fixed 412-site 2017 scaling and V0.69 calipers. Calendar is a sample, not full annual climate. Complete 1080 target hours required at each endpoint; unavailable weather kept separate, not a failed match. No new fog fit; recurrence results reused. Climate calipers cover selected coarse weather variables, not local terrain, land cover, rainfall, soil, or causal isolation. Recurrent observed matched-report differences are not physical annual fog hours. No species responses. Both-year joint counts descriptive, not independent regional replications."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan")
    for k in ("root","out"):a.add_argument("--"+k,required=True)
    a=sub.add_parser("weather")
    a.add_argument("--planroot",required=True);a.add_argument("--out",required=True);a.add_argument("--year",type=int,required=True);a.add_argument("--shard",type=int,required=True)
    a=sub.add_parser("run")
    for k in ("root","planroot","weather","climate","recurrence","out"):a.add_argument("--"+k,required=True)
    a=vars(p.parse_args());mode=a.pop("mode")
    if mode=="weather":
        if a["year"] not in YEARS:raise ValueError("year")
        acquire_weather(pathlib.Path(a["planroot"])/str(a["year"]),a["out"],a["shard"],6,year=a["year"])
    else:globals()[mode](**a)
