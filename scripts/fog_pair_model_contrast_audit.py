"""V0.82 direct comparison on common calendar-weighted fog contrasts."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.fog_model_diel_validation import MODELS,HOURS
from kiri.fog_pair_model_contrast import evaluate
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_climate_cv import fit_predict
from kiri.transition_prior import offsets_from_summary
from scripts.fog_model_diel_recurrence import weather_frame,predict_calendar
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fog_pair_local_weather_balance import metadata
from scripts.fog_pair_report_ascertainment import lattice
from scripts.fresh_onset_transfer import PRIMARY_OFFSET
from scripts.fog_transition_benchmark import FS
from scripts.fog_diel_source_calibration import RICH

PAIR=["station_a","station_b","caliper","method"]
NAMES=(*MODELS,"rich","rich_temporal","rich_exclude_zone","rich_temporal_exclude_zone","discovery","sample",*(m+"_matched" for m in MODELS))

def climate_source(exposure,climate,s):
    a=pd.read_csv(pathlib.Path(exposure)/"station_exposure.csv.gz",usecols=["STATION","known","observed_fog","label_coverage","observed_frequency"],dtype={"STATION":str})
    b=pd.read_csv(pathlib.Path(climate)/"site_predictors.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    q=a.merge(b,on="STATION",validate="one_to_one")
    if len(q)!=520 or q.known.sum()!=171929 or q.observed_fog.sum()!=1314 or set(q.STATION)&set(s.id) or set(q.block)&set(s.block):
        raise ValueError("source identity")
    q=q[q.label_coverage.ge(.8)].copy()
    if len(q)!=99 or not np.isfinite(q[RICH+["log_temporal_frequency","observed_frequency"]].to_numpy(float)).all():
        raise ValueError("source support")
    return q

def climate_predictions(a,c,p):
    z=c.merge(p.groupby("STATION").onset_only.mean().rename("model_mean").reset_index(),on="STATION",validate="one_to_one")
    z["log_temporal_frequency"]=np.log1p(z.model_mean/.01)
    if len(z)!=71:raise ValueError("climate target denominator")
    out=z[["STATION","zone"]].copy()
    for exclude in (False,True):
        suffix="_exclude_zone" if exclude else ""
        for name,fs in (("rich",RICH),("rich_temporal",RICH+["log_temporal_frequency"])):
            out[name+suffix]=np.nan
            for zone,g in z.groupby("zone") if exclude else [("all",z)]:
                train=a[a.zone.ne(zone)] if exclude else a
                if len(train)<20 or train.observed_frequency.gt(0).sum()<5:
                    raise ValueError("source zone support")
                out.loc[g.index,name+suffix]=fit_predict(train[fs],train.observed_frequency,g[fs])
    return out.set_index("STATION")

def summary(g):
    r={"selected":len(g),"reference_evaluable":int(g.reference_gate.sum()),"models":{},"decomposition":{}}
    for name in NAMES:
        v=g[g.reference_gate&g[name].notna()]
        y=v.reference.to_numpy(float);p=v[name].to_numpy(float)
        sign=np.where(abs(y)<=1e-12,0,np.sign(y));d=np.where(abs(p)<=1e-12,0,np.sign(p))
        rr=dict(**rate_metrics(y,p),evaluable=len(v),distinct=int((sign!=0).sum()),
            correct=int(((sign==d)&(sign!=0)).sum()),reversed=int((sign*d<0).sum()),ties=int((d==0).sum()))
        bound=np.where(v.reference_lower.gt(1e-12),1,np.where(v.reference_upper.lt(-1e-12),-1,0))
        rr.update(bound_identified=int((bound!=0).sum()),bound_correct=int(((bound==d)&(bound!=0)).sum()))
        r["models"][name]=rr
    for name in MODELS:
        v=g[g.reference_gate&g["sample"].notna()&g[name].notna()&g[name+"_matched"].notna()]
        if not len(v):r["decomposition"][name]={"pairs":0};continue
        cal=v["sample"]-v.reference;model=v[name+"_matched"]-v["sample"];support=v[name]-v[name+"_matched"]
        total=v[name]-v.reference
        if not np.allclose(total,cal+model+support,rtol=0,atol=1e-12):raise ValueError("contrast error identity")
        r["decomposition"][name]=dict(pairs=len(v),rmse={k:float(np.sqrt(np.mean(x*x))) for k,x in [("calendar",cal),("model",model),("support",support),("total",total)]})
    return r

def recurrence(g):
    r={}
    for name in NAMES:
        x=g.pivot(index=["station_a","station_b"],columns="year",values=name).reindex(columns=YEARS).to_numpy(float)
        y=g.pivot(index=["station_a","station_b"],columns="year",values="reference").reindex(columns=YEARS).to_numpy(float)
        ok=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1)
        d=ok&(abs(y)>1e-12).all(axis=1)
        correct=d&(x*y>1e-12*abs(y)).all(axis=1)
        r[name]=dict(selected=len(x),both_evaluable=int(ok.sum()),both_distinct=int(d.sum()),both_correct=int(correct.sum()))
    return r

def run(root,plan,weather,climate,model,reports,recurrence_root,source_exposure,source_climate,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p,s,q=frozen(root)
    if len(q)!=70 or len(s)!=71:raise ValueError("fixed denominator")
    source=climate_source(source_exposure,source_climate,s)
    ar=pd.read_csv(pathlib.Path(climate)/"site_year_climate.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    c=pd.read_csv(pathlib.Path(climate)/"pair_year_climate_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    old=pd.read_csv(pathlib.Path(recurrence_root)/"pair_year_recurrence.csv.gz",dtype={"station_a":str,"station_b":str})
    if any(len(x)!=140 or x.duplicated(PAIR+["year"]).any() for x in (c,old)):raise ValueError("prior identity")
    c["climate_both_years"]=c.groupby(PAIR).climate_caliper_ok.transform("all")
    m=pathlib.Path(model);bundle=joblib.load(m/"transition_models.joblib")
    if bundle["features"]!=FS or bundle["status"]!="2021_replayed_era5_transition_models" or json.loads((m/"replay.json").read_text())["status"]!="verified_2021_frozen_replay":raise ValueError("model identity")
    offsets=offsets_from_summary(json.loads((m/"summary.json").read_text()))
    if not np.isclose(offsets["q01"]["offset"],PRIMARY_OFFSET,rtol=0,atol=1e-12):raise ValueError("offset")
    rows=[]
    for year in YEARS:
        f,w,cl=weather_frame(s,plan,weather,year,ar)
        pred,info=predict_calendar(f,w,bundle,offsets)
        if info["complete_sites"]!=71 or len(pred)!=76680:raise ValueError("V0.81 score denominator")
        cp=climate_predictions(source,cl,pred)
        t=pd.date_range(f"{year}-01-01",periods=HOURS,freq="h",tz="UTC")
        planned=t.isin(f.slot.unique());target=t.isin(f.loc[f.hour_in_window.ge(3),"slot"].unique())
        if (planned.sum(),target.sum())!=(1152,1080):raise ValueError("calendar")
        pa={}
        for sid,g in pred.groupby("STATION"):
            h=((g.slot-t[0]).dt.total_seconds()/3600).to_numpy()
            if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("slot")
            pa[sid]={}
            for name in MODELS:
                a=np.full(HOURS,np.nan);a[h.astype(int)]=g[name].to_numpy(float);pa[sid][name]=a
        # All model predictions before target reports are opened.
        d=metadata(reports,year);arr=lattice(d,s,year)
        z=[]
        for sa,sb in q[["station_a","station_b"]].drop_duplicates().itertuples(index=False,name=None):
            r=evaluate(arr[sa],arr[sb],pa[sa],pa[sb],planned,target)
            row=dict(station_a=sa,station_b=sb)
            for name,v in r.items():
                row[name]=v["delta"]
                row.update({name+"_"+k:x for k,x in v.items() if k!="delta"})
            for k in ("rich","rich_temporal","rich_exclude_zone","rich_temporal_exclude_zone"):
                row[k]=float(cp.loc[sa,k]-cp.loc[sb,k])
            z.append(row)
        v=q.merge(pd.DataFrame(z),on=["station_a","station_b"],validate="many_to_one").assign(year=year)
        v["discovery"]=v.sample_delta
        for k in ("annual","reference","sample","reference_lower","reference_upper",*NAMES):
            v[k]=pd.to_numeric(v[k],errors="raise").astype(float)
        check=v.merge(old[old.year.eq(year)][PAIR+["full_gate","full_delta"]],on=PAIR,validate="one_to_one")
        if len(check)!=70 or not check.annual_gate.eq(check.full_gate).all() or not np.allclose(check.annual,check.full_delta,rtol=0,atol=1e-12,equal_nan=True):
            raise ValueError("V0.71 annual replay")
        v=v.merge(c[c.year.eq(year)][PAIR+["climate_caliper_ok","climate_both_years"]],on=PAIR,validate="one_to_one")
        rows.append(v)
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"pair_model_common_calendar.csv.gz",index=False)
    r=dict(status="model_vs_synchronous_observed_contrast",source_runs=[49085724067,49069648423,49069984825,49058917775,49059339549],source_sites=len(source),groups={})
    for (cal,method),g in d.groupby(["caliper","method"]):
        r["groups"][cal+"__"+method]={}
        for subset,v in [("all",g),("climate_both_years",g[g.climate_both_years])]:
            r["groups"][cal+"__"+method][subset]=dict(years={str(y):summary(w) for y,w in v.groupby("year")},both_years=recurrence(v))
    r["warning"]="Fixed V0.55/58 model, V0.72 71 selected endpoints, same two observed years. Exact V0.71 annual contrast replay, then exclude all1152 planned model-input hours from reference, min10 matched days in each month x UTC6h stratum. Score difference on full1080 model slots with same weights, sample/matched model on simultaneous known target slots min2 days per stratum. Different time supports remain but no reference leakage. Classification bounds on common valid visibility in disjoint reference assume known positives correct; not physical fog truth. Fixed V0.60 rich and rich+temporal ridge10 source99 sites coverage>=80%, source target IDs/blocks disjoint, source sparse pooled rate rather than synchronous standardized contrast, benchmark not matched-support model. Target zone exclusion sensitivity. Discovery contrast is historical local-observation comparator, not deployable raster predictor. No target fitting, no rematching, no new independent year, no biological response. Small dependent selected pairs; descriptive accuracy only. Error components algebraic, not independent variance. No global layer."
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    compact={g:{s:dict(both_years=v["both_years"],years={y:dict(reference_evaluable=z["reference_evaluable"],models={k:x for k,x in z["models"].items() if k in ("onset_only","rich","rich_temporal","rich_exclude_zone","rich_temporal_exclude_zone","discovery","sample")},decomposition=z["decomposition"]["onset_only"]) for y,z in v["years"].items()}) for s,v in w.items()} for g,w in r["groups"].items()}
    print(json.dumps(dict(status=r["status"],groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","plan","weather","climate","model","reports","recurrence-root","source-exposure","source-climate","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
