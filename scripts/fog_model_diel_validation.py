"""V0.79 direct frozen model diel exposure validation on disjoint annual reports."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_model_diel_validation import MODELS,METRICS,site_profiles,HOURS
from kiri.satellite_metrics import solar_elevation
from kiri.temporal_exposure import rate_metrics,rho
from kiri.exposure_climate_cv import zone_gain
from scripts.fresh_onset_transfer import read_plan
from scripts.synchronous_fog_contrast_audit import lattice
KEYS=["STATION","slot"]

def summary(q,metric,models):
    y=q["reference_"+metric].to_numpy(float)
    r=dict(sites=len(q),zones=int(q.zone.nunique()),positive_sites=int((q.reference_mean>0).sum()),models={},paired={})
    if len(q)<30 or q.zone.nunique()<5 or (q.reference_mean>0).sum()<5:
        r["gate"]=False;return r
    r["gate"]=True
    vals={name:q[name+"_"+metric].to_numpy(float) for name in models}
    if metric=="contrast":
        vals["zero_contrast"]=np.zeros(len(q))
    elif metric in ("day","night"):
        # Same onset-only mean, but deliberately no diel distinction.
        vals["equal_day_night"]=q.onset_only_mean.to_numpy(float)
    for name,p in vals.items():
        if not np.isfinite(p).all():raise ValueError("nonfinite common score")
        r["models"][name]=rate_metrics(y,p)
        if metric=="contrast":
            s=np.sign(y);t=np.sign(p);both=(s!=0)&(t!=0)
            b=np.where(q.reference_contrast_lower>0,1,np.where(q.reference_contrast_upper<0,-1,0))
            r["models"][name].update(nonzero_both=int(both.sum()),same_nonzero=int((both&(s==t)).sum()),
                robust_reference=int((b!=0).sum()),robust_reference_direction_agreement=int(((b!=0)&(b==t)).sum()))
    pairs=[("raw","onset_only"),("baseline","onset_only"),("static_prior","onset_only")]
    if metric=="contrast":pairs.append(("zero_contrast","onset_only"))
    if metric in ("day","night"):pairs.append(("equal_day_night","onset_only"))
    if "observed_sparse" in vals:pairs.extend([("observed_sparse","onset_only"),("onset_only","onset_only_matched")])
    for a,b in pairs:
        if a in vals and b in vals:r["paired"][a+"__"+b]=zone_gain(y,vals[a],vals[b],q.zone)
    return r

def run(plan,prediction,annual,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s,c,f=read_plan(plan)
    s=s.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"}).sort_values("STATION").reset_index(drop=True)
    meta=json.loads((pathlib.Path(prediction)/"summary.json").read_text())
    if meta["status"]!="fresh_2017_frozen_onset_transfer" or meta["feature_fraction"]!=1 or len(s)!=412:raise ValueError("wrong V0.58")
    p=pd.read_csv(pathlib.Path(prediction)/"predictions.csv.gz",usecols=KEYS+["fog",*MODELS],dtype={"STATION":str})
    p.slot=pd.to_datetime(p.slot,utc=True,errors="raise")
    if len(p)!=444960 or p.duplicated(KEYS).any() or (int(p.fog.notna().sum()),int(p.fog.eq(1).sum()))!=(146477,1406):raise ValueError("V0.58 denominator")
    target_frame=f[f.hour_in_window.ge(3)]
    if len(p.merge(target_frame[KEYS],on=KEYS,validate="one_to_one"))!=len(target_frame):raise ValueError("target replay")
    y,_=lattice(annual,"annual_reports.csv.gz",2017,s,(1184365,11085))
    t=pd.date_range("2017-01-01",periods=HOURS,freq="h",tz="UTC")
    planned=t.isin(c.slot);target=t.isin(c.loc[c.hour_in_window.ge(3),"slot"])
    if planned.sum()!=1152 or target.sum()!=1080 or (planned&~target).sum()!=72:raise ValueError("calendar")
    h=(p.slot-t[0]).dt.total_seconds().to_numpy()/3600
    if not np.equal(h,h.astype(int)).all() or ((h<0)|(h>=HOURS)).any():raise ValueError("hour grid")
    a=p.STATION.map(dict(zip(s.STATION,range(len(s))))).to_numpy(int);b=h.astype(int)
    arrays={}
    for k in ("fog",*MODELS):
        z=np.full((len(s),HOURS),np.nan);z[a,b]=p[k].to_numpy(float);arrays[k]=z
    if not np.array_equal(np.isfinite(arrays["baseline"]),np.broadcast_to(target,(len(s),HOURS))):raise ValueError("full prediction support")
    rows=[]
    for i,r in enumerate(s.to_dict("records")):
        sun=solar_elevation(t,r["LONGITUDE"],r["LATITUDE"])
        pred={k:arrays[k][i] for k in MODELS}
        for coverage in (.5,.3):
            z=site_profiles(y[i],arrays["fog"][i],pred,sun,planned,target,coverage)
            rows.append(dict(STATION=r["STATION"],zone=r["zone"],block=r["block"],coverage=coverage,
                ELEVATION=r["ELEVATION"],**{name+"_"+k:v for name,x in z.items() for k,v in x.items()}))
    d=pd.DataFrame(rows)
    d.to_csv(out/"site_diel_model_reference.csv.gz",index=False)
    report=dict(status="fixed_sparse_fog_models_disjoint_diel_reference",source_runs=[49058648262,49066003702],
        sites=len(s),planned_hours=int(planned.sum()),scored_hours=int(target.sum()),reference_hours=int((~planned).sum()),groups={})
    for cov,g in d.groupby("coverage"):
        m=g.reference_gate&g.onset_only_gate
        if any(not g[k+"_gate"].eq(g.onset_only_gate).all() for k in MODELS):raise ValueError("model support mismatch")
        v=g[m].copy();w=v[v.observed_sparse_gate].copy()
        r=dict(planned=len(g),reference_eligible=int(g.reference_gate.sum()),model_eligible=int(g.onset_only_gate.sum()),common_eligible=len(v),matched_sparse_eligible=len(w),metrics={},matched={})
        for metric in METRICS:
            r["metrics"][metric]=summary(v,metric,MODELS)
            r["matched"][metric]=summary(w,metric,(*MODELS,"observed_sparse",*(k+"_matched" for k in MODELS)))
        report["groups"][str(cov)]=r
    report["warning"]="Frozen V0.58 2021-trained scores on 2017 fixed 1080-hour calendar; all1152 scheduled hours including warm-up excluded from reference. V0.65 annual observed labels reused, exact replay of all146477 known sparse model labels. Reference is finite disjoint conditional report-state mean, not true annual physical fog. Solar elevation nominal site/time; separate month-length standardized day>=10deg and night<=-5deg, reference >=50% known per month/regime, >=10 days and10 hours (30% fixed sensitivity); model calendar >=2 distinct days/6 hours in all month/regimes, exact complete scores. Sparse observed comparator uses archived native-geometry-filtered labels with >=30% of planned sparse slots and >=2 days/6 hours each month/regime; score matched to same known slots. Different observed calendar supports may remain; no imputation, no tuning or new model fitting. Mean is equal-regime average, not all-hour occupancy. Zero contrast and equal day/night predictions are explicit no-diel controls, not climatological models. Geographic-zone bootstrap conditional on frozen scores and observed support. Prior target-year results inspected elsewhere; new target contrast only, no new independent year or guarantee for unobserved sites, no biological layer release. Missing-label bounds apply only to unobserved report-state on the disjoint reference calendar, not sensor error."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("plan","prediction","annual","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.plan,a.prediction,a.annual,a.out)
