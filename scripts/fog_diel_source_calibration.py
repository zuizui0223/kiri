"""V0.80 source-only site calibration and disjoint diel exposure error attribution."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_model_diel_validation import profile,HOURS,MODELS
from kiri.fog_diel_source_calibration import calibrate,coherent,features,error_partition,TARGETS
from kiri.satellite_metrics import solar_elevation
from kiri.temporal_exposure import rate_metrics,rho
from kiri.exposure_climate_cv import zone_gain
from scripts.exposure_beyond_climate import RICH
from scripts.station_temporal_exposure import build

KEYS=["STATION","slot"]
RICH=RICH+["night_absent","day_absent"]
SETS={"constant":[],"pooled_model":["model_log_mean"],
      "diel_model":["model_log_mean","model_asinh_contrast"],
      "rich":RICH,"rich_pooled":RICH+["model_log_mean"],
      "rich_diel":RICH+["model_log_mean","model_asinh_contrast"]}
COUNTS={.5:(49,49),.3:(80,68)}

def source_profiles(plan,parent,sensitivity):
    f=pd.read_csv(pathlib.Path(plan)/"queries.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    f.slot=pd.to_datetime(f.slot,utc=True,errors="raise")
    if len(f)!=599040 or f.duplicated(KEYS).any() or not f.slot.dt.year.eq(2019).all() or "fog" in f:
        raise ValueError("source calendar")
    z=build(pathlib.Path(parent),pathlib.Path(sensitivity))
    ff=f[f.hour_in_window.ge(3)][KEYS+["LATITUDE","LONGITUDE","ELEVATION","zone","block"]]
    z=z.merge(ff,on=KEYS,validate="one_to_one",suffixes=("","_plan"))
    if len(z)!=561600 or not z.block.astype(str).eq(z.block_plan.astype(str)).all() or not np.allclose(z.ELEVATION,z.ELEVATION_plan,atol=1e-9,rtol=0):
        raise ValueError("source plan replay")
    t=pd.date_range("2019-01-01",periods=HOURS,freq="h",tz="UTC")
    target=t.isin(ff.slot.unique())
    if target.sum()!=1080:raise ValueError("source target hours")
    rows=[]
    for sid,g in z.groupby("STATION",sort=True):
        if len(g)!=1080 or g.slot.duplicated().any() or g[["LATITUDE","LONGITUDE","ELEVATION","block","zone"]].nunique().ne(1).any():
            raise ValueError("site geometry or denominator")
        first=g.iloc[0];h=((g.slot-t[0]).dt.total_seconds()/3600).to_numpy()
        if not np.equal(h,h.astype(int)).all() or not target[h.astype(int)].all():
            raise ValueError("source hour lattice")
        h=h.astype(int)
        sun=solar_elevation(t,first.LONGITUDE,first.LATITUDE)
        a=np.full(HOURS,np.nan);a[h]=g.fog.to_numpy(float)
        m=np.full(HOURS,np.nan);m[h]=g.onset_only.to_numpy(float)
        if not np.array_equal(np.isfinite(m),target):raise ValueError("source score support")
        o=profile(a,sun,target,.30,2,6);p=profile(m,sun,target,1.,2,6)
        rows.append(dict(STATION=sid,block=str(first.block),zone=str(first.zone),
          **{"observed_"+k:v for k,v in o.items()},**{"onset_only_"+k:v for k,v in p.items()}))
    q=pd.DataFrame(rows)
    if len(q)!=520 or q.block.duplicated().any() or int(q.observed_day_known.sum()+q.observed_night_known.sum())>171929:
        raise ValueError("source denominator")
    return q

def join_climate(q,root,filename,expected):
    p=pd.read_csv(pathlib.Path(root)/filename,dtype={"STATION":str,"zone":str,"block":str})
    if len(p)!=expected or p.STATION.duplicated().any() or p.block.duplicated().any() or not np.isfinite(p[RICH].to_numpy(float)).all():
        raise ValueError("climate frame")
    z=q.merge(p[["STATION","block","zone",*RICH]],on="STATION",validate="many_to_one",suffixes=("","_climate"))
    if len(z)!=len(q) or not z.block.astype(str).eq(z.block_climate.astype(str)).all() or not z.zone.astype(str).eq(z.zone_climate.astype(str)).all():
        raise ValueError("climate geometry")
    return z.drop(columns=["block_climate","zone_climate"])

def fit_all(a,b,exclude):
    p={name:{k:np.full(len(b),np.nan) for k in TARGETS} for name in SETS}
    counts={}
    for zone in sorted(b.zone.unique()) if exclude else ["all"]:
        m=b.zone.eq(zone).to_numpy() if exclude else np.ones(len(b),bool)
        q=a[a.zone.ne(zone)] if exclude else a
        counts[str(zone)]=len(q)
        if len(q)<30 or q.block.nunique()<15 or (q.observed_mean>0).sum()<5:return None,counts
        for name,fs in SETS.items():
            r=calibrate(q,b.loc[m],fs)
            for k,v in r.items():p[name][k][m]=v
    if any(not np.isfinite(x).all() for v in p.values() for x in v.values()):
        raise ValueError("incomplete calibration")
    return p,counts

def score(b,p):
    report={}
    pairs=[("rich","rich_pooled"),("rich_pooled","rich_diel"),("rich","rich_diel"),
           ("pooled_model","diel_model"),("onset_only","diel_model"),("static_prior","diel_model")]
    for metric in TARGETS:
        y=b["reference_"+metric].to_numpy(float)
        vals={name:v[metric] for name,v in p.items()}
        vals.update({name:b[name+"_"+metric].to_numpy(float) for name in MODELS})
        if metric=="contrast":vals["zero_contrast"]=np.zeros(len(b))
        if b.observed_sparse_gate.all():vals["observed_sparse"]=b["observed_sparse_"+metric].to_numpy(float)
        r=dict(models={name:rate_metrics(y,v) for name,v in vals.items()},paired={})
        for x,z in pairs:
            r["paired"][x+"__"+z]=zone_gain(y,vals[x],vals[z],b.zone)
        if metric=="contrast":
            for name,v in vals.items():
                s=np.sign(y);t=np.sign(v);robust=np.where(b.reference_contrast_lower>0,1,np.where(b.reference_contrast_upper<0,-1,0))
                r["models"][name].update(nonzero_both=int(((s!=0)&(t!=0)).sum()),same_nonzero=int(((s==t)&(s!=0)).sum()),
                    robust_reference=int((robust!=0).sum()),robust_reference_direction_agreement=int(((robust!=0)&(robust==t)).sum()))
        report[metric]=r
    return report

def partition(b):
    out={}
    for name in ("raw","onset_only","static_prior"):
        r={}
        for metric in TARGETS:
            x=error_partition(b["reference_"+metric],b["observed_sparse_"+metric],b[name+"_matched_"+metric],b[name+"_"+metric])
            e={k:float(np.mean(v*v)) for k,v in x.items()}
            cross={a+"__"+c:float(2*np.mean(x[a]*x[c])) for a,c in [("calendar","model"),("calendar","support"),("model","support")]}
            if not np.isclose(e["total"],sum(e[k] for k in ("calendar","model","support"))+sum(cross.values()),rtol=0,atol=1e-12):raise ValueError("MSE identity")
            r[metric]=dict(mse=e,cross_terms=cross,bias={k:float(v.mean()) for k,v in x.items()},
                abs_error_dominance_model=int((abs(x["model"])>abs(x["calendar"])).sum()),
                median_absolute_error={k:float(np.median(abs(v))) for k,v in x.items()},
                rho_model_vs_calendar=rho(x["model"],x["calendar"]))
        out[name]=r
    return out

def run(plan,parent,sensitivity,source_climate,target_climate,reference,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=source_profiles(plan,parent,sensitivity)
    a=join_climate(a,source_climate,"site_predictors.csv.gz",520)
    meta=json.loads((pathlib.Path(reference)/"summary.json").read_text())
    if meta["status"]!="fixed_sparse_fog_models_disjoint_diel_reference":raise ValueError("wrong target reference")
    b=pd.read_csv(pathlib.Path(reference)/"site_diel_model_reference.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    if len(b)!=824 or b.duplicated(["STATION","coverage"]).any() or set(b.STATION)&set(a.STATION) or set(a.block)&set(b.block):
        raise ValueError("source target overlap or identity")
    b=join_climate(b,target_climate,"site_predictors_2017.csv.gz",412)
    a.to_csv(out/"source_site_profiles_2019.csv.gz",index=False)
    a=features(a[a.observed_gate&a.onset_only_gate].copy())
    report=dict(status="source_only_diel_calibration_and_exact_error_partition",source_runs=[49047898112,49057915346,49059339549,49060015645,49084456858],
      source=dict(planned=520,eligible=len(a),zones=int(a.zone.nunique()),blocks=int(a.block.nunique()),positive=int(a.observed_mean.gt(0).sum())),
      predictor_sets=SETS,groups={})
    rows=[]
    for cov,g in b.groupby("coverage"):
        v=features(g[g.reference_gate&g.onset_only_gate].copy())
        w=v[v.observed_sparse_gate].copy()
        if (len(v),len(w))!=COUNTS[float(cov)] or v.block.duplicated().any():raise ValueError("fixed target gate")
        r=dict(sites=len(v),zones=int(v.zone.nunique()),common_sparse_sites=len(w),error_partition=partition(w),calibration={})
        for mode,exclude in [("source_only",False),("exclude_target_zone",True)]:
            p,counts=fit_all(a,v,exclude)
            z=dict(gate=p is not None,source_counts=counts)
            if p is not None:
                z["metrics"]=score(v,p)
                tab=v[["STATION","block","zone","coverage",*["reference_"+k for k in TARGETS]]].copy()
                for name,vals in p.items():
                    for k,x in vals.items():tab[name+"_"+k]=x
                rows.append(tab.assign(mode=mode))
            r["calibration"][mode]=z
        report["groups"][str(cov)]=r
    if rows:pd.concat(rows,ignore_index=True).to_csv(out/"calibrated_diel_predictions_2017.csv.gz",index=False)
    report["warning"]="New source-only site calibration using already inspected 2019 V0.55/V0.57 sparse conditional report labels and fixed 2021-trained scores. 2017 V0.79 reference excludes all model calendar slots, but target outcomes previously inspected; exploratory transfer not untouched validation. Fit separate day/night square-root ridge alpha10 on identical source sites with complete month-regime support, derive coherent M,C. Source labels from sparse calendar, not annual reference, no target labels in features or fitting. Fixed rich climate summaries from V0.60/61 and pooled/shape model features, no target tuning; leave-target-zone-out sensitivity. Equal site weighting, geographic-zone bootstrap descriptive. Error identity full score-reference = sparse observed-reference + matched score-sparse observed + full score-matched score; terms refer to different support or same observed states as indicated, MSE has cross terms and is not causal or independent variance decomposition. Conditional observed rates, not true annual fog or physical liquid water. No biological layer release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("plan","parent","sensitivity","source-climate","target-climate","reference","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.plan,a.parent,a.sensitivity,a.source_climate,a.target_climate,a.reference,a.out)
