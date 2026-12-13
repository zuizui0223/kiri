"""V0.28: audit fixed dense-reference learning across regions and a reused 2017 cohort.

No refit, no new data, no target model selection. 2017 is a retrospective
transfer check of V0.27's already frozen models, not an untouched holdout.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scripts.physics_ml_disjoint_reference_2017 import read
from scripts.physics_ml_dense_reference_transfer import CANDIDATES,FS
from scripts.physics_ml_exposure_increment import metrics
from scripts.physics_ml_exposure_bounds_audit import influence,rate_bounds,pair_order

PRIMARY=["rich","rich_offset","offset_half_geometry_static","offset_half_full"]
PAIRS=[("sparse_"+k,"dense_"+k) for k in CANDIDATES]+[
    ("dense_rich_offset","dense_offset_half_geometry_static"),
    ("dense_offset_half_surface","dense_offset_half_geometry_static"),
    ("dense_offset_half_geometry_static","dense_offset_half_full")]
NAMES=[p+k for p in ("sparse_","dense_") for k in CANDIDATES]
EXPECTED={2016:34,2018:64}
MODES=("all_source","exclude_target_zone")

def fixed_predict(q,b,mode):
    z=q.copy()
    for k in NAMES:z[k]=np.nan
    for zone in sorted(z.zone.unique()) if mode==MODES[1] else [None]:
        m=b["byzone"].get(zone,b["models"]) if mode==MODES[1] else b["models"]
        if m is None:raise ValueError("frozen zone blocked")
        ix=z.zone.eq(zone) if mode==MODES[1] else pd.Series(True,index=z.index)
        for k in NAMES:
            z.loc[ix,k]=np.clip(m[k].predict(z.loc[ix,FS[k.split("_",1)[1]]]),0,1)**2
    if not np.isfinite(z[NAMES].to_numpy(float)).all():raise ValueError("nonfinite fixed predictions")
    return z

def support(d):
    v=d.ELEVATION.to_numpy(float)
    return dict(sites=len(d),zones=int(d.zone.nunique()),
        elevation_median=float(np.median(v)) if len(v) else None,
        high1500=int((v>=1500).sum()),
        high500=int((v>=500).sum()),
        weather_coverage_median=float(d.weather_coverage.median()) if len(d) else None)

def assess(q):
    if q.STATION.duplicated().any() or q.zone.nunique()<5 or len(q)<30:raise ValueError("fixed site support")
    q=q.assign(observed_rate=q.ref_rate,observed_fog=q.ref_fog,known_n=q.ref_known,n=q.ref_n)
    if not np.allclose(q.ref_rate,q.ref_fog/q.ref_known,rtol=0,atol=1e-12):raise ValueError("rate replay")
    lo,hi=rate_bounds(q.ref_fog,q.ref_known,q.ref_n)
    r=dict(**support(q),positive=int(q.ref_fog.gt(0).sum()),
        median_reference_coverage=float((q.ref_known/q.ref_n).median()),
        models={k:metrics(q.ref_rate,q[k]) for k in NAMES},contrasts={})
    for a,b in PAIRS:
        z=influence(q,a,b)
        z["orders"]=pair_order(q[a],q[b],lo,hi)
        e=(q[a]-q.ref_rate)**2-(q[b]-q.ref_rate)**2
        z["positive_sites"]=int(e.gt(0).sum())
        z["equal_zone_interval"]=equal_zone_interval(q,e)
        r["contrasts"][a+"__"+b]=z
    return r

def equal_zone_interval(q,e):
    z=q.assign(delta=e).groupby("zone").delta.mean().to_numpy(float)
    rng=np.random.default_rng(628)
    draws=z[rng.integers(0,len(z),(2000,len(z)))].mean(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()

def compact(r):
    return dict(sites=r["sites"],zones=r["zones"],positive=r["positive"],high1500=r["high1500"],
        coverage=r["median_reference_coverage"],models=r["models"],contrasts={
          k:{**{f:v[f] for f in ("equal_site_gain","equal_zone_gain","equal_zone_interval",
                "paired_zone_interval","zones_positive","zones_total","max_zone_share_positive_gain",
                "leave_zone_out_fixed_prediction_gain_min","leave_zone_out_nonpositive","positive_sites","orders")},
                "missing_lower_site":v["bounds_equal_site"]["bounds"]["1.0"]["lower"],
                "missing_lower_zone":v["bounds_equal_zone"]["bounds"]["1.0"]["lower"]}
          for k,v in r["contrasts"].items()})

def run(frozen,target2016,target2018,target2017,out):
    frozen,target2016,target2018,target2017,out=map(pathlib.Path,(frozen,target2016,target2018,target2017,out))
    out.mkdir(parents=True,exist_ok=True)
    m=json.loads((frozen/"summary.json").read_text())
    if not m["gate"] or (m["planned"],m["eligible"],m["zones"],m["positive"])!=(520,93,23,67):
        raise ValueError("source freeze identity")
    b=joblib.load(frozen/"site_models.joblib")
    if b["source_year"]!=2019 or b["source_sites"]!=93 or b["features"]!=FS:raise ValueError("model bundle")
    a=read(frozen/"source_reference.csv.gz")
    tr=a[a.eligible&a.matched_n.ge(30)&a.sparse_rate.notna()].copy()
    if len(tr)!=93 or len(a)!=520 or set(a.STATION)!=set(b["source_ids"]):raise ValueError("source replay")
    r=dict(status="retrospective_dense_reference_geographic_influence",
        source_support=dict(planned=support(a),eligible=support(tr)),
        cohorts={},groups={},warning="Frozen V0.27 models, no fit or selection. 2017 reference and predictors reused from V0.21, not untouched. Zone deletion is fixed-prediction influence, not retraining. Missing-label bounds condition on fixed predictions; no guarantee for unobserved sites or physical annual fog.")
    rows=[]
    for year,root in [(2016,target2016),(2018,target2018)]:
        s=json.loads((root/"summary.json").read_text())
        if s["status"]!="dense_reference_transfer" or s["year"]!=year or s["eligible"]!=EXPECTED[year]:
            raise ValueError("V0.27 target identity")
        x=read(root/"reference_sites.csv.gz")
        z=read(root/"transfer_predictions.csv.gz")
        if x.STATION.duplicated().any() or z.duplicated(["mode","STATION"]).any():raise ValueError("duplicate target")
        r["cohorts"][str(year)]=dict(planned=support(x),eligible=support(x[x.eligible]))
        for mode in MODES:
            q=z[z["mode"].eq(mode)].copy()
            if len(q)!=EXPECTED[year] or set(q.STATION)!=set(x[x.eligible].STATION):raise ValueError("cohort replay")
            if set(q.STATION)&set(b["source_ids"]) or set(q.block)&set(b["source_blocks"]):raise ValueError("source overlap")
            p=fixed_predict(q,b,mode)
            if not np.allclose(p[NAMES],q[NAMES],atol=1e-10,rtol=0):raise ValueError("V0.27 frozen prediction replay")
            v=assess(p);key=f"{year}:{mode}";r["groups"][key]=v
            print(json.dumps(dict(group=key,**compact(v)),allow_nan=False),flush=True)
            rows.append(p.assign(group=key))
    s=json.loads((target2017/"summary.json").read_text())
    if s["status"]!="disjoint_night_reference_exposure_validation":raise ValueError("V0.21 provenance")
    x=read(target2017/"site_predictions.csv.gz")
    fs=sorted(set(sum(FS.values(),[])))
    ok=x.dense_eligible&x.weather_coverage.ge(.8)&np.isfinite(x[fs].to_numpy(float)).all(axis=1)
    z=x[ok].copy()
    if len(x)!=389 or x.STATION.duplicated().any() or (len(z),z.zone.nunique(),int(z.ref_fog.gt(0).sum()))!=(54,18,39):
        raise ValueError("V0.21 support replay")
    if set(z.STATION)&set(b["source_ids"]) or set(z.block)&set(b["source_blocks"]):raise ValueError("2017 source overlap")
    r["cohorts"]["2017"]=dict(planned=support(x),eligible=support(z))
    for mode in MODES:
        p=fixed_predict(z,b,mode)
        for name,q in [("dense",p),("new_test_block",p[p.new_test_block].copy())]:
            if len(q)!=(54 if name=="dense" else 47):raise ValueError("fixed 2017 subgroup")
            v=assess(q);key=f"2017:{mode}:{name}";r["groups"][key]=v
            print(json.dumps(dict(group=key,**compact(v)),allow_nan=False),flush=True)
            rows.append(q.assign(group=key))
    pd.concat(rows,ignore_index=True).to_csv(out/"fixed_predictions.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps(dict(status=r["status"],source_support=r["source_support"],cohorts=r["cohorts"]),allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("frozen","target2016","target2018","target2017","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
