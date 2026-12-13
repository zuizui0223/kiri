"""V0.83 source-only spatial residual transfer to disjoint reference sites/pairs."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.fog_spatial_residual import predict,select,CANDIDATES,SPATIAL,JOINT
from kiri.fog_calendar_partition import weights,HOURS
from kiri.temporal_exposure import rate_metrics
from kiri.exposure_climate_cv import zone_gain,fit_predict
from scripts.fog_pair_model_contrast_audit import climate_source,PAIR
from scripts.fog_pair_year_recurrence import frozen,YEARS
from scripts.fresh_onset_transfer import read_plan
from scripts.synchronous_fog_contrast_audit import lattice
from scripts.fog_diel_source_calibration import RICH

NAMES=(*CANDIDATES,"selected_spatial","selected_joint")

def source_cv(a,mode):
    q=a.copy().reset_index(drop=True)
    for k in CANDIDATES:q["pred_"+k]=np.nan
    q["nearest_km"]=np.nan
    groups=q.groupby("STATION",sort=True) if mode=="leave_site" else q.groupby("zone",sort=True)
    for _,v in groups:
        train=q.drop(index=v.index)
        if train.observed_frequency.gt(0).sum()<5:raise ValueError("source positive support")
        p,d=predict(train,v,RICH)
        for k,x in p.items():q.loc[v.index,"pred_"+k]=x
        q.loc[v.index,"nearest_km"]=d["nearest_km"]
    y=q.observed_frequency.to_numpy(float)
    r={k:rate_metrics(y,q["pred_"+k]) for k in CANDIDATES}
    choices={"selected_spatial":select(r,SPATIAL),"selected_joint":select(r,JOINT)}
    return dict(sites=len(q),zones=int(q.zone.nunique()),metrics=r,choices=choices,median_nearest_km=float(q.nearest_km.median())),q

def target_predict(a,b,exclude,choices):
    q=b.copy().reset_index(drop=True)
    if q.STATION.duplicated().any() or set(a.STATION)&set(q.STATION) or set(a.block)&set(q.block):raise ValueError("target overlap")
    for k in NAMES:q[k]=np.nan
    for k in ("nearest_km","nearest_climate","neighbors_300km"):q[k]=np.nan
    groups=q.groupby("zone",sort=True) if exclude else [("all",q)]
    for zone,g in groups:
        tr=a[a.zone.ne(zone)] if exclude else a
        p,d=predict(tr,g,RICH)
        # Exact V0.82 base-model replay, independent of residual smoothing.
        base=fit_predict(tr[RICH],tr.observed_frequency,g[RICH])
        if not np.allclose(p["rich"],base,rtol=0,atol=1e-12):raise ValueError("climate base replay")
        for k,x in p.items():q.loc[g.index,k]=x
        for k,name in choices.items():q.loc[g.index,k]=p[name]
        for k,x in d.items():q.loc[g.index,k]=x
    if not np.isfinite(q[list(NAMES)+["nearest_km","nearest_climate","neighbors_300km"]].to_numpy(float)).all():raise ValueError("incomplete spatial predictions")
    return q

def reference2017(plan,annual):
    s,c,_=read_plan(plan)
    s=s.rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"}).sort_values("STATION").reset_index(drop=True)
    if len(s)!=412:raise ValueError("2017 plan")
    y,t=lattice(annual,"annual_reports.csv.gz",2017,s,(1184365,11085))
    time=pd.date_range("2017-01-01",periods=HOURS,freq="h",tz="UTC")
    planned=time.isin(c.slot)
    if planned.sum()!=1152:raise ValueError("model calendar")
    rows=[]
    for i,r in enumerate(s.to_dict("records")):
        m=np.isfinite(y[i])&np.isfinite(t[i])&~planned
        w,n=weights(m,10)
        rows.append(dict(STATION=r["STATION"],reference_gate=w is not None,reference_min_days=n,reference_known=int(m.sum()),
          reference=float(np.dot(w[m],y[i,m])) if w is not None else None))
    return pd.DataFrame(rows)

def site_score(q):
    v=q[q.reference_gate].copy()
    r=dict(planned=len(q),evaluable=len(v),zones=int(v.zone.nunique()),models={},paired={})
    if len(v)<30 or v.zone.nunique()<5 or v.reference.gt(0).sum()<5:return r
    y=v.reference.to_numpy(float)
    r["models"]={k:rate_metrics(y,v[k]) for k in NAMES}
    for k in NAMES:
        if k!="rich":r["paired"][k]=zone_gain(y,v.rich,v[k],v.zone)
    r["distance_groups"]={}
    for name,m in [("nearest_le500",v.nearest_km.le(500)),("nearest_gt500",v.nearest_km.gt(500))]:
        g=v[m];r["distance_groups"][name]=dict(sites=len(g),models={k:rate_metrics(g.reference,g[k]) for k in ("rich","selected_spatial","selected_joint")})
    return r

def pair_scores(g):
    v=g[g.reference_gate]
    r=dict(selected=len(g),evaluable=len(v),models={})
    y=v.reference.to_numpy(float)
    for k in (*NAMES,"discovery","onset_only"):
        x=v[k].to_numpy(float);ok=np.isfinite(x)&np.isfinite(y)
        signs=np.where(abs(y[ok])>1e-12,np.sign(y[ok]),0);p=np.where(abs(x[ok])>1e-12,np.sign(x[ok]),0)
        r["models"][k]=dict(**rate_metrics(y[ok],x[ok]),evaluable=int(ok.sum()),correct=int(((signs==p)&(signs!=0)).sum()),reversed=int((signs*p<0).sum()))
    return r

def pair_recurrence(g):
    r={}
    y=g.pivot(index=["station_a","station_b"],columns="year",values="reference").reindex(columns=YEARS).to_numpy(float)
    for k in (*NAMES,"discovery","onset_only"):
        x=g.pivot(index=["station_a","station_b"],columns="year",values=k).reindex(columns=YEARS).to_numpy(float)
        ok=np.isfinite(x).all(axis=1)&np.isfinite(y).all(axis=1);d=ok&(abs(y)>1e-12).all(axis=1)
        r[k]=dict(selected=len(x),both_evaluable=int(ok.sum()),both_distinct=int(d.sum()),both_correct=int((d&(x*y>1e-12*abs(y)).all(axis=1)).sum()))
    return r

def run(root,source_exposure,source_climate,target_climate,plan,annual,climate,pairs,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,s,q=frozen(root)
    a=climate_source(source_exposure,source_climate,s)
    if len(a)!=99 or a.block.nunique()!=99:raise ValueError("source gate")
    report=dict(status="source_only_spatial_residual_transfer",source_runs=[49058917775,49059339549,49060015645,49066003702,49069984825,49086712636],source_cv={},site_validation={},pair_validation={})
    choices={};cv=[]
    for mode in ("leave_site","leave_zone"):
        r,z=source_cv(a,mode);report["source_cv"][mode]=r;choices[mode]=r["choices"];cv.append(z.assign(cv_mode=mode))
    pd.concat(cv,ignore_index=True).to_csv(out/"source_spatial_cv.csv.gz",index=False)
    # No target reference used to choose kernel, penalty or scale.
    b=pd.read_csv(pathlib.Path(target_climate)/"site_predictors_2017.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    c=pd.read_csv(pathlib.Path(climate)/"site_year_climate.csv.gz",dtype={"STATION":str,"block":str,"zone":str})
    if len(b)!=412 or len(c)!=213 or c.duplicated(["STATION","year"]).any() or set(b.STATION)&set(a.STATION) or set(b.block)&set(a.block):
        raise ValueError("target frame")
    # Predict label-free site tables before loading any reference.
    estimates={}
    for mode,exclude,cv_mode in (("source_only",False,"leave_site"),("exclude_target_zone",True,"leave_zone")):
        estimates[2017,mode]=target_predict(a,b,exclude,choices[cv_mode])
        for yr in YEARS:
            z=c[c.year.eq(yr)].copy()
            if len(z)!=71 or set(z.STATION)!=set(s.id):raise ValueError("V0.72 endpoint identity")
            estimates[yr,mode]=target_predict(a,z,exclude,choices[cv_mode])
    ref=reference2017(plan,annual)
    if len(ref)!=412:raise ValueError("reference frame")
    d=[]
    for mode in ("source_only","exclude_target_zone"):
        z=estimates[2017,mode].merge(ref,on="STATION",validate="one_to_one")
        if len(z)!=412:raise ValueError("site join")
        report["site_validation"][mode]=site_score(z)
        d.append(z.assign(mode=mode))
    pd.concat(d,ignore_index=True).to_csv(out/"spatial_residual_predictions_2017.csv.gz",index=False)
    prior=json.loads((pathlib.Path(pairs)/"summary.json").read_text())
    if prior["status"]!="model_vs_synchronous_observed_contrast":raise ValueError("V0.82 parent")
    pp=pd.read_csv(pathlib.Path(pairs)/"pair_model_common_calendar.csv.gz",dtype={"station_a":str,"station_b":str})
    if len(pp)!=140 or pp.duplicated(PAIR+["year"]).any():raise ValueError("pair denominator")
    exp=pd.concat([q.assign(year=yr) for yr in YEARS],ignore_index=True)
    z=pp.merge(exp[PAIR+["year","direction","sample_delta"]],on=PAIR+["year"],validate="one_to_one",suffixes=("","_frozen"))
    if len(z)!=140 or not z.direction.eq(z.direction_frozen).all() or not np.allclose(z.sample_delta,z.sample_delta_frozen,atol=1e-12,rtol=0):
        raise ValueError("frozen pair replay")
    tables=[]
    for mode in ("source_only","exclude_target_zone"):
        rows=[]
        for year in YEARS:
            v=pp[pp.year.eq(year)].copy()
            x=estimates[year,mode].set_index("STATION")
            old=v["rich_exclude_zone" if mode=="exclude_target_zone" else "rich"].to_numpy(float).copy()
            for k in NAMES:
                v[k]=v.station_a.map(x[k])-v.station_b.map(x[k])
            if not np.allclose(v.rich,old,atol=1e-12,rtol=0):raise ValueError("V0.82 base contrast replay")
            for k in ("nearest_km","nearest_climate","neighbors_300km"):
                v[k+"_a"]=v.station_a.map(x[k]);v[k+"_b"]=v.station_b.map(x[k])
            rows.append(v.assign(mode=mode))
        t=pd.concat(rows,ignore_index=True);tables.append(t)
        rr={}
        for (cal,method),g in t.groupby(["caliper","method"]):
            rr[cal+"__"+method]={}
            for subset,v in (("all",g),("climate_both_years",g[g.climate_both_years])):
                rr[cal+"__"+method][subset]=dict(years={str(yr):pair_scores(w) for yr,w in v.groupby("year")},both_years=pair_recurrence(v))
        report["pair_validation"][mode]=rr
    pd.concat(tables,ignore_index=True).to_csv(out/"spatial_residual_pair_predictions.csv.gz",index=False)
    report["warning"]="Source-only 2019 99 high-coverage stations; climate ridge10 on sqrt rate, two-stage residual kernel ridge penalty1, Euclidean chord exponential spatial scales100/300/1000/3000km, equal-group climate distance Gaussian scale.5 and product kernels. These are fixed diagnostic candidates, not fitted GP uncertainty. Select spatial-only and joint candidates including no correction from source leave-one-site CV for source-only transfer, leave-zone-out CV for exclude-target-zone; source CV repeated folds dependent. Target IDs and 2deg blocks disjoint. 2017 site reference excludes all1152 input hours, uses V0.71-style month/UTC6h weights on each site's own valid reports, min10 days each stratum. 2018/19 pair reference exactly V0.82 common synchronous support, selected pairs, no target tuning or rematching. Source pooled sparse rates differ in calendar support from reference. Source residuals from in-sample ridge mean; shrinkage is a diagnostic, not optimized covariance or causal effect. Geography interpolation cannot resolve local unmeasured processes. Missing report labels remain unknown; no annual physical fog or biological layer release. Report all fixed scales, primary selected models frozen by source CV."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    small={mode:{g:{s:{k:v for k,v in z["both_years"].items() if k in ("rich","selected_spatial","selected_joint","discovery","onset_only")} for s,z in w.items()} for g,w in rr.items()} for mode,rr in report["pair_validation"].items()}
    print(json.dumps(dict(status=report["status"],source_cv=report["source_cv"],site_validation=report["site_validation"],pair_recurrence=small),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("root","source-exposure","source-climate","target-climate","plan","annual","climate","pairs","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(**vars(a))
