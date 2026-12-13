"""V0.81 replay frozen probability model and source calibration in 2018/19.

Use the archived V0.72 weather, never fit on endpoint outcomes. Reference
excludes the entire 1152-hour planned calendar, including warm-up.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.era5_transition_calendar import add_lag_features
from kiri.fog_transition import propagate
from kiri.fog_run_probability import smooth
from kiri.transition_prior import offsets_from_summary,shift_odds
from kiri.fog_model_diel_validation import MODELS,METRICS,profile,HOURS
from kiri.fog_diel_source_calibration import features,TARGETS
from kiri.satellite_metrics import solar_elevation
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_climate_cv import zone_gain
from scripts.fresh_onset_transfer import PRIMARY_OFFSET
from scripts.fog_transition_benchmark import FS,REQ
from scripts.weather_only_transfer import predict
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_pair_climate_recurrence import make_plan,GEOM
from scripts.fog_pair_local_weather_balance import metadata
from scripts.fog_pair_report_ascertainment import lattice
from scripts.exposure_beyond_climate import summarize_weather
from scripts.fog_diel_source_calibration import fit_all,SETS,RICH

KEYS=["STATION","slot"]
PAIR=["station_a","station_b","caliper","method"]
CAL_MODELS=tuple(SETS)
NAMES=(*MODELS,*CAL_MODELS)
COVERAGES=(.5,.3)

def weather_frame(s,plan,weather,year,archive):
    f=pd.read_csv(pathlib.Path(plan)/str(year)/"queries.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    f.slot=pd.to_datetime(f.slot,utc=True,errors="raise")
    e=make_plan(s,year)
    ck=f.merge(e,on=KEYS,validate="one_to_one",suffixes=("","_expected"))
    if len(ck)!=len(f) or len(f)!=len(e) or len(f)!=71*1152 or "fog" in f:
        raise ValueError("V0.72 calendar identity")
    for k in GEOM+["window","hour_in_window"]:
        if k in ("LATITUDE","LONGITUDE","ELEVATION"):
            ok=np.allclose(ck[k],ck[k+"_expected"],rtol=0,atol=1e-10)
        else:ok=ck[k].astype(str).eq(ck[k+"_expected"].astype(str)).all()
        if not ok:raise ValueError("plan drift "+k)
    paths=sorted(pathlib.Path(weather).glob(f"frozen-pair-climate-v072-{year}-*/weather.csv.gz"))
    if len(paths)!=6:raise ValueError("six weather shards")
    w=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True)
    w.slot=pd.to_datetime(w.slot,utc=True,errors="raise")
    if w.duplicated(KEYS).any() or len(w)!=len(f) or "fog" in w:
        raise ValueError("weather denominator")
    if len(f.merge(w[KEYS],on=KEYS,validate="one_to_one"))!=len(f):raise ValueError("weather identity")
    c=summarize_weather(f,w,year=year,n_sites=71)
    old=archive[archive.year.eq(year)]
    z=c.merge(old,on="STATION",validate="one_to_one",suffixes=("","_old"))
    if len(z)!=71 or not np.allclose(z[RICH],z[[k+"_old" for k in RICH]],rtol=0,atol=1e-10):
        raise ValueError("V0.72 rich climate replay")
    return f,w,c

def predict_calendar(f,w,bundle,offsets):
    d=add_lag_features(f.merge(w,on=KEYS,validate="one_to_one"))
    d=d[d.hour_in_window.ge(3)].copy()
    d["feature_ok"]=d[REQ+["wind_ms_lag1"]].notna().all(axis=1)
    te=d[d.feature_ok].sort_values(KEYS).copy()
    te["baseline"]=predict(bundle["base"],te)
    te["q01"]=predict(bundle["transitions"][0],te)
    te["q11"]=predict(bundle["transitions"][1],te)
    te["q01_corrected"]=shift_odds(te.q01,PRIMARY_OFFSET)
    te["static_prior"]=shift_odds(te.baseline,offsets["baseline"]["offset"])
    rows=[]
    for _,v in te.groupby("STATION",sort=False):
        v=v.copy()
        link=(v.slot.diff().eq(pd.Timedelta(hours=1))&v.window.eq(v.window.shift())).to_numpy()
        v["raw"],age=propagate(v.q01,v.q11,v.baseline,link)
        v["onset_only"],age2=propagate(v.q01_corrected,v.q11,v.baseline,link)
        if not np.array_equal(age,age2):raise ValueError("reset mismatch")
        v["smoothed"]=smooth(v.baseline,link,bundle["coupling_strength"])
        rows.append(v[KEYS+list(MODELS)])
    z=pd.concat(rows,ignore_index=True)
    if z.duplicated(KEYS).any() or not np.isfinite(z[list(MODELS)].to_numpy(float)).all():
        raise ValueError("score identity")
    return z,dict(planned_rows=len(d),scored_rows=len(z),complete_sites=int(z.groupby("STATION").size().eq(1080).sum()))

def model_profiles(s,p,f,year):
    t=pd.date_range(f"{year}-01-01",periods=HOURS,freq="h",tz="UTC")
    target=t.isin(f.loc[f.hour_in_window.ge(3),"slot"].unique())
    planned=t.isin(f.slot.unique())
    if (planned.sum(),target.sum())!=(1152,1080):raise ValueError("calendar")
    by={sid:g for sid,g in p.groupby("STATION")}
    sun={};rows=[]
    for r in s.to_dict("records"):
        sid=r["id"];solar=solar_elevation(t,r["LON"],r["LAT"]);sun[sid]=solar
        g=by.get(sid,p.iloc[:0]);h=((g.slot-t[0]).dt.total_seconds()/3600).to_numpy()
        if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any() or not target[h.astype(int)].all():
            raise ValueError("score slots")
        a={}
        for k in MODELS:
            y=np.full(HOURS,np.nan);y[h.astype(int)]=g[k].to_numpy(float)
            a[k]=profile(y,solar,target,1.,2,6)
        row=dict(STATION=sid,block=r["block"],zone=r["zone"],ELEVATION=r["ELEV(M)"])
        row.update({k+"_"+m:x for k,z in a.items() for m,x in z.items()})
        rows.append(row)
    return pd.DataFrame(rows),sun,planned

def reference_profiles(s,arrays,sun,planned):
    rows=[]
    for r in s.to_dict("records"):
        sid=r["id"];a=arrays[sid]
        for cov in COVERAGES:
            z=profile(a["fog"],sun[sid],~planned,cov,10,10)
            rows.append(dict(STATION=sid,coverage=cov,**{"reference_"+k:v for k,v in z.items()}))
    return pd.DataFrame(rows)

def pair_table(q,b,yr,cov,mode,climate):
    # Compare differences of site-specific day/night profiles. This is
    # NOT the original V0.71 synchronous common-hour estimand.
    cols=[k+"_"+m for k in ("reference",*NAMES) for m in TARGETS]
    s=b[["STATION","reference_gate","onset_only_gate",*cols]]
    if s.STATION.duplicated().any():raise ValueError("duplicate site")
    z=q.merge(s.add_suffix("_a"),left_on="station_a",right_on="STATION_a",validate="many_to_one")
    z=z.merge(s.add_suffix("_b"),left_on="station_b",right_on="STATION_b",validate="many_to_one")
    z=z.merge(climate[climate.year.eq(yr)][PAIR+["climate_caliper_ok","climate_both_years"]],on=PAIR,validate="one_to_one")
    if len(z)!=len(q):raise ValueError("pair count")
    rows=[]
    for r in z.to_dict("records"):
        ok=bool(r["reference_gate_a"] and r["reference_gate_b"] and r["onset_only_gate_a"] and r["onset_only_gate_b"])
        for metric in TARGETS:
            row={k:r[k] for k in PAIR+["direction","climate_caliper_ok","climate_both_years"]}
            row.update(year=yr,coverage=cov,mode=mode,metric=metric,gate=ok)
            for name in ("reference",*NAMES):
                a=r[name+"_"+metric+"_a"];b=r[name+"_"+metric+"_b"]
                row[name]=float(a-b) if np.isfinite([a,b]).all() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)

def site_score(b):
    v=b[b.reference_gate&b.onset_only_gate].copy()
    report=dict(planned=len(b),evaluable=len(v),zones=int(v.zone.nunique()),metrics={})
    if len(v)<20 or v.zone.nunique()<5 or (v.reference_mean>0).sum()<5:return report
    for metric in TARGETS:
        y=v["reference_"+metric].to_numpy(float)
        pred={name:v[name+"_"+metric].to_numpy(float) for name in NAMES}
        if any(not np.isfinite(p).all() for p in pred.values()):raise ValueError("site score support")
        report["metrics"][metric]=dict(models={k:rate_metrics(y,p) for k,p in pred.items()},paired={
           k+"__"+j:zone_gain(y,pred[k],pred[j],v.zone) for k,j in (("rich","rich_pooled"),("rich_pooled","rich_diel"),("rich","rich_diel"),("onset_only","rich_diel"))})
    return report

def pair_score(g):
    v=g[g.gate].copy()
    r=dict(selected=len(g),evaluable=len(v),models={})
    if not len(v):return r
    y=v.reference.to_numpy(float)
    for name in NAMES:
        p=v[name].to_numpy(float)
        if not np.isfinite(p).all():raise ValueError("pair score support")
        sign=np.where(abs(y)<=1e-12,0,np.sign(y));s=np.where(abs(p)<=1e-12,0,np.sign(p))
        r["models"][name]=dict(**rate_metrics(y,p),distinct=int((sign!=0).sum()),
             decisions=int((s!=0).sum()),correct=int(((s==sign)&(sign!=0)).sum()),
             reversed=int((s*sign<0).sum()),aligned_discovery=int((s*v.direction>0).sum()))
    return r

def both_years(g):
    r={}
    for name in NAMES:
        z=g.assign(pred=g[name].where(g.gate),ref=g.reference.where(g.gate))
        p=z.pivot(index=["station_a","station_b"],columns="year",values="pred").reindex(columns=YEARS).to_numpy(float)
        y=z.pivot(index=["station_a","station_b"],columns="year",values="ref").reindex(columns=YEARS).to_numpy(float)
        ok=np.isfinite(p).all(axis=1)&np.isfinite(y).all(axis=1)
        d=ok&(abs(y)>1e-12).all(axis=1)
        correct=d&(p*y>1e-12*np.abs(y)).all(axis=1)
        r[name]=dict(selected=len(p),both_evaluable=int(ok.sum()),both_distinct_reference=int(d.sum()),both_correct=int(correct.sum()))
    return r

def run(root,plan,weather,climate,source,model,reports,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    if len(q)!=70 or len(s)!=71:raise ValueError("frozen pair identity")
    src=pathlib.Path(source)
    meta=json.loads((src/"summary.json").read_text())
    if meta["status"]!="source_only_diel_calibration_and_exact_error_partition" or meta["predictor_sets"]!=SETS:
        raise ValueError("V0.80 calibration identity")
    a=pd.read_csv(src/"source_site_profiles_2019.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    if len(a)!=520 or set(a.STATION)&set(s.id) or set(a.block)&set(s.block):
        raise ValueError("source target overlap")
    a=features(a[a.observed_gate&a.onset_only_gate].copy())
    if len(a)!=90 or a.zone.nunique()!=21 or a.block.nunique()!=90:
        raise ValueError("source gate")
    ar=pd.read_csv(pathlib.Path(climate)/"site_year_climate.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    c=pd.read_csv(pathlib.Path(climate)/"pair_year_climate_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(c)!=140 or c.duplicated(PAIR+["year"]).any():raise ValueError("climate pair identity")
    c["climate_both_years"]=c.groupby(PAIR).climate_caliper_ok.transform("all")
    m=pathlib.Path(model);bundle=joblib.load(m/"transition_models.joblib")
    if bundle["features"]!=FS or bundle["status"]!="2021_replayed_era5_transition_models" or json.loads((m/"replay.json").read_text())["status"]!="verified_2021_frozen_replay":
        raise ValueError("frozen model identity")
    offsets=offsets_from_summary(json.loads((m/"summary.json").read_text()))
    if not np.isclose(offsets["q01"]["offset"],PRIMARY_OFFSET,rtol=0,atol=1e-12):
        raise ValueError("offset drift")
    report=dict(status="frozen_diel_model_recurrence_2018_2019",source_runs=[49084946893,49069984825,49047898112,49070245428],
      source_sites=len(a),support={},sites={},pairs={})
    tables=[];pairs=[]
    for year in YEARS:
        f,w,cl=weather_frame(s,plan,weather,year,ar)
        pred,info=predict_calendar(f,w,bundle,offsets)
        b,sun,planned=model_profiles(s,pred,f,year)
        b=b.merge(cl[["STATION",*RICH]],on="STATION",validate="one_to_one")
        report["support"][str(year)]={**info,"diel_profile_sites":int(b.onset_only_gate.sum())}
        eligible=features(b[b.onset_only_gate].copy())
        # Compute both calibration modes BEFORE opening observation labels.
        plans={}
        for mode,exclude in (("source_only",False),("exclude_target_zone",True)):
            pp,counts=fit_all(a,eligible,exclude)
            if pp is None:raise ValueError("calibration support")
            z=b.copy()
            for name,v in pp.items():
                for k,x in v.items():z.loc[eligible.index,name+"_"+k]=x
            plans[mode]=z
        obs=metadata(reports,year);arr=lattice(obs,s,year)
        ref=reference_profiles(s,arr,sun,planned)
        for mode,b in plans.items():
            b=b.merge(ref,on="STATION",validate="one_to_many")
            for cov in COVERAGES:
                z=b[b.coverage.eq(cov)].copy()
                if len(z)!=71:raise ValueError("site denominator")
                report["sites"][f"{year}__{mode}__{cov}"]=site_score(z)
                tables.append(z.assign(year=year,mode=mode))
                pairs.append(pair_table(q,z,year,cov,mode,c))
    d=pd.concat(pairs,ignore_index=True)
    d.to_csv(out/"pair_diel_prediction_recurrence.csv.gz",index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/"site_diel_prediction_recurrence.csv.gz",index=False)
    for (cov,mode,cal,method,metric),g in d.groupby(["coverage","mode","caliper","method","metric"]):
        report["pairs"][f"{cov}__{mode}__{cal}__{method}__{metric}"]={}
        for subset,v in (("all_frozen",g),("climate_both_years",g[g.climate_both_years])):
            report["pairs"][f"{cov}__{mode}__{cal}__{method}__{metric}"][subset]=dict(years={str(y):pair_score(w) for y,w in v.groupby("year")},both_years=both_years(v))
    report["warning"]="Fixed V0.55 model and V0.58 onset offset; V0.80 source-only 2019 calibration training90 sites, identical fixed feature sets/ridge, exclude target zone sensitivity. V0.72 archived 71 target sites were selected on 2017 observed contrast, not representative and not new independent spatial sites. 2018/19 target IDs/2deg blocks disjoint from all520 source sites, but 2019 same year as calibration. All predictions before opening target labels; no target fitting. Same monthly diel profile gates as V0.79, exclude1152 model-input hours including warmup from each year reference. Full label-free scores only, incomplete profiles unavailable; reference rates conditional on observed reports. Pair contrast is difference of site-specific month-standardized rates (not the synchronous V0.71 contrast); each site has its own observation and solar regime support. Pair direction evaluated against the actual same-metric reference in each year, not assuming 2017 selection direction for diel contrast. Climate subset descriptive, no rematching. Site-zone bootstrap descriptive; selected pairs and years dependent, no formal population inference. No new biology or globally valid raster."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    # Compact CI log; full detailed tables in artifact.
    compact={k:{"evaluable":v["evaluable"],"zones":v["zones"],"metrics":{m:dict(models={n:x for n,x in r["models"].items() if n in ("rich","rich_diel","onset_only")},paired=r["paired"]) for m,r in v["metrics"].items()}} for k,v in report["sites"].items()}
    psmall={k:{s:v["both_years"] for s,v in r.items()} for k,r in report["pairs"].items() if k.startswith("0.5__") and "__cal95__" in k}
    print(json.dumps(dict(status=report["status"],support=report["support"],sites=compact,pairs=psmall),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","plan","weather","climate","source","model","reports","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
