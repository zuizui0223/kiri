"""V0.22: partition sparse modeled night exposure error against disjoint reports.
No fit, new weather, or post-outcome site selection. Reuse V0.21 frozen models.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import scipy,sklearn,xgboost as xgb,joblib
from scripts.physics_ml_disjoint_reference_2017 import read,frame,reference_mask,HOURS,EVENT,KEYS,GEO
from scripts.physics_ml_vertical_geometry_controls import features,FEATURES
from scripts.physics_ml_height_offset_intervention import intervention
from scripts.physics_ml_residual import prepare,supported
from scripts.weather_only_transfer import predict
from scripts.physics_ml_static_context_calibration import calibration_features,score
from scripts.physics_ml_exposure_increment import WEATHER,RAW,metrics,gain
from kiri.satellite_metrics import solar_elevation

def partition(v,terms):
    """Equal-site MSE identity: diagonal and signed cross terms."""
    z=v[terms].to_numpy(float)
    if not len(z) or not np.isfinite(z).all():raise ValueError("invalid decomposition")
    cols={k:z[:,i]**2 for i,k in enumerate(terms)}
    for i,a in enumerate(terms):
        for j in range(i+1,len(terms)):
            cols[a+"__"+terms[j]]=2*z[:,i]*z[:,j]
    e=z.sum(axis=1)**2
    if not np.allclose(e,np.column_stack(list(cols.values())).sum(axis=1),rtol=1e-10,atol=1e-12):
        raise ValueError("MSE identity")
    q=pd.DataFrame(cols).assign(zone=v.zone.to_numpy(),total=e)
    r=dict(mse=float(e.mean()),rmse=float(np.sqrt(e.mean())),
        components={k:float(x.mean()) for k,x in cols.items()},
        component_bias={k:float(v[k].mean()) for k in terms})
    # Resample whole zones, keeping the fixed sites and models unchanged.
    g=q.groupby("zone").agg(["sum","size"])
    fields=list(cols)+["total"]
    a=np.stack([g[(k,"sum")].to_numpy() for k in fields],axis=1)
    n=g[("total","size")].to_numpy()
    rng=np.random.default_rng(221)
    ii=rng.integers(0,len(g),(2000,len(g)))
    draws=a[ii].sum(axis=1)/n[ii].sum(axis=1)[:,None]
    r["zone_intervals"]={k:np.quantile(draws[:,j],[.025,.975]).tolist() for j,k in enumerate(fields)}
    r["zones"]=len(g)
    return r

def matched_reference(v,mask,sample_hours):
    """Observed sample-clock/month composition; never weight by fog state."""
    s=pd.DatetimeIndex(sample_hours)
    count=pd.Series(1.,index=pd.MultiIndex.from_arrays([s.month,s.hour])).groupby(level=[0,1]).sum()
    vals=[];weights=[]
    for (m,h),w in count.items():
        q=v[mask&(HOURS.month==m)&(HOURS.hour==h)]
        q=q[np.isfinite(q)]
        if len(q)<10:return np.nan
        vals.append(float(q.mean()));weights.append(float(w))
    return float(np.average(vals,weights=weights)) if vals else np.nan

def run(parent,control,old,context,planroot,reference_root,surface,result,annual,out):
    parent,control,old,context,planroot,reference_root,result,annual,out=map(pathlib.Path,
        (parent,control,old,context,planroot,reference_root,result,annual,out))
    out.mkdir(parents=True,exist_ok=True)
    spec=json.loads((result/"summary.json").read_text())
    if spec["status"]!="disjoint_night_reference_exposure_validation":raise ValueError("wrong result")
    p=json.loads((planroot/"plan.json").read_text());f=frame(p)
    b=joblib.load(old/"models.joblib");c=joblib.load(control/"models.joblib")
    cal=joblib.load(context/"calibrators.joblib");frozen=joblib.load(planroot/"site_models.joblib")
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if frozen["versions"]!=versions or cal["versions"]!=versions or b["features"]!=FEATURES:raise ValueError("frozen identity")
    if json.loads((parent/"summary.json").read_text())["versions"]!=versions:raise ValueError("parent runtime")
    if len(f)!=33890 or f.STATION.nunique()!=389:raise ValueError("plan replay")
    w=read(surface)
    if w.duplicated(KEYS).any() or w.fog.notna().any():raise ValueError("not label-free weather")
    ck=w[KEYS+GEO].merge(f[KEYS+GEO],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for k in GEO:
        if not np.allclose(ck[k],ck[k+"_plan"],rtol=0,atol=1e-10):raise ValueError("geometry replay")
    d=supported(prepare(features(w.drop(columns="fog"))))
    need=WEATHER+RAW[:3]+["physics_proximity"]
    d=intervention(d[np.isfinite(d[need].to_numpy(float)).all(axis=1)].copy())
    q=d[KEYS].copy()
    q["surface"]=predict(c["models"]["surface"],d)
    q["geometry_static"]=predict(b["models"]["geometry"],d.assign(height_offset_m=d.h_static))
    q["full"]=predict(b["models"]["full"],d)
    z=score(calibration_features(d,c["models"]["surface"]),cal["models"])
    q=q.merge(z[KEYS+["cal_signed_offset"]],on=KEYS,validate="one_to_one")
    for k in EVENT:q[k]=.5*q[k]+.5*b["training_rate"]
    # All scores obtained before the observation mask is joined.
    labels=read(reference_root/"sample_labels.csv.gz")
    if labels.duplicated(KEYS).any() or len(labels)!=len(f) or (int(labels.fog.notna().sum()),int(labels.fog.sum()))!=(14552,93):
        raise ValueError("sample label replay")
    full=f[KEYS].merge(q,on=KEYS,how="left",validate="one_to_one").merge(labels,on=KEYS,validate="one_to_one")
    common=full[EVENT].notna().all(axis=1)
    if not full[EVENT].notna().eq(common,axis=0).all().all():raise ValueError("unequal score support")
    full["common"]=common
    saved=read(result/"site_predictions.csv.gz")
    if saved.STATION.duplicated().any() or len(saved)!=389:raise ValueError("site replay")
    s=saved[saved.dense_eligible&saved.weather_coverage.ge(.8)].copy()
    if (len(s),s.zone.nunique(),int(s.ref_fog.gt(0).sum()))!=(54,18,39):raise ValueError("dense group replay")
    paths=sorted(annual.rglob("annual_reports.csv.gz"))
    if len(paths)!=4:raise ValueError("four annual shards")
    y=pd.concat([read(x) for x in paths],ignore_index=True)
    if y.duplicated(KEYS).any() or (int(y.fog.notna().sum()),int(y.fog.sum()))!=(1184365,11085):
        raise ValueError("annual count replay")
    day=pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).normalize().unique()
    plans={str(a["id"]):a for a in p["sites"]}
    annual_by={k:v for k,v in y.groupby("STATION")}
    sample_by={k:v for k,v in full.groupby("STATION")}
    records=[]
    for row in s.to_dict("records"):
        sid=row["STATION"];meta=plans[sid];g=annual_by[sid].copy()
        ok=(g.LATITUDE-meta["LAT"]).abs().le(.001)&((g.LONGITUDE-meta["LON"]+180)%360-180).abs().le(.001)&(g.ELEVATION-meta["ELEV(M)"]).abs().le(10)
        ok &= solar_elevation(g.slot.dt,g.LONGITUDE,g.LATITUDE)<=-5
        g["fog"]=g.fog.where(ok)
        ix=HOURS.get_indexer(g.slot)
        if (ix<0).any():raise ValueError("wrong annual lattice")
        v=np.full(len(HOURS),np.nan);v[ix]=g.fog.to_numpy(float)
        mask=reference_mask(HOURS,meta["LON"],meta["LAT"],day)
        if (int(mask.sum()),int(np.isfinite(v[mask]).sum()),int(np.nansum(v[mask])))!=(row["ref_n"],row["ref_known"],row["ref_fog"]):
            raise ValueError("dense reference replay")
        u=sample_by[sid]
        ix=HOURS.get_indexer(u.slot)
        if (ix<0).any() or mask[ix].any() or not np.allclose(v[ix],u.fog,rtol=0,atol=0,equal_nan=True):
            raise ValueError("sample/reference replay")
        kk=u.fog.notna();matched=kk&u.common
        if (len(u),int(kk.sum()),int(u.fog.sum()),int(u.common.sum()))!=(row["sample_n"],row["sample_known"],row["sample_fog"],row["weather_n"]):
            raise ValueError("sample denominator")
        if matched.sum()<30:raise ValueError("insufficient matched sample")
        r=dict(STATION=sid,zone=row["zone"],block=row["block"],new_test_block=row["new_test_block"],
            sample_n=len(u),sample_known=int(kk.sum()),sample_matched=int(matched.sum()),ref_n=int(mask.sum()),
            ref_known=int(np.isfinite(v[mask]).sum()),ref_fog=int(np.nansum(v[mask])),
            ref_rate=float(np.nanmean(v[mask])),sample_rate=float(u.loc[kk,"fog"].mean()),
            matched_rate=float(u.loc[matched,"fog"].mean()),
            ref_matched_clock=matched_reference(v,mask,u.loc[matched,"slot"]))
        for k in EVENT:
            pa=float(u.loc[u.common,k].mean());pk=float(u.loc[matched,k].mean())
            if not np.isclose(pa,row["mean_"+k],rtol=0,atol=1e-8):raise ValueError("frozen mean replay "+k)
            r["all_"+k]=pa;r["known_"+k]=pk
        records.append(r)
    a=pd.DataFrame(records)
    report=dict(status="retrospective_disjoint_exposure_error_partition",source_run=49076055855,
        groups={},warning="Exact descriptive error identities on fixed 2017 report panels, not causal attribution. Cross terms may be negative. Matched reference uses observed sample month/UTC-hour counts, no target fitting. Missing reports and reference hours can be nonrepresentative; no annual physical fog claim.")
    for name,t in [("dense",a),("new_test_block",a[a.new_test_block]),
                   ("clock_matched",a[a.ref_matched_clock.notna()])]:
        r=dict(sites=len(t),zones=int(t.zone.nunique()),models={},partitions={})
        if len(t):
            r["observed_sample"]=metrics(t.ref_rate,t.sample_rate)
            for k in EVENT:
                u=t.copy()
                # p_all - r = reporting mask + same-hour score error
                # + weather-support selection + sparse-calendar difference.
                u["report_mask"]=u["all_"+k]-u["known_"+k]
                u["same_hour_model"]=u["known_"+k]-u.matched_rate
                u["weather_mask"]=u.matched_rate-u.sample_rate
                u["calendar"]=u.sample_rate-u.ref_rate
                terms=["report_mask","same_hour_model","weather_mask","calendar"]
                if not np.allclose(u[terms].sum(axis=1),u["all_"+k]-u.ref_rate,atol=1e-12,rtol=0):raise ValueError("site error identity")
                rr=partition(u,terms)
                if not np.isclose(rr["rmse"],metrics(u.ref_rate,u["all_"+k])["rmse"],atol=1e-12):raise ValueError("aggregate error identity")
                r["models"][k]=dict(full_mean=metrics(u.ref_rate,u["all_"+k]),
                    known_mean=metrics(u.ref_rate,u["known_"+k]),
                    same_hour=metrics(u.matched_rate,u["known_"+k]))
                r["partitions"][k]=rr
                if name=="clock_matched":
                    u["sample_day"]=u.matched_rate-u.ref_matched_clock
                    u["clock_mix"]=u.ref_matched_clock-u.ref_rate
                    r["partitions"][k+"_clock"]=partition(u,["report_mask","same_hour_model","sample_day","clock_mix"])
            for k in EVENT:r["models"][k]["oracle_vs_model"]=gain(t.assign(observed_rate=t.ref_rate),"sample_rate","all_"+k)
        report["groups"][name]=r
        print(json.dumps(dict(group=name,**r),allow_nan=False),flush=True)
    a.to_csv(out/"site_error_components.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","control","old","context","planroot","reference_root","surface","result","annual","out"):
        p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
