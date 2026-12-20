"""V0.40: geographic diversification of 2024 training, no target-year fitting.
Exploratory transfer on already inspected 2020/2023 panels. All models compare
identical test rows and use the same reference Brier baseline per regime.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.weather_only_transfer import load,raw,predict,SETS,REQ
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.probability_diagnostics import calibration_diagnostics
from scripts.satellite_station_panel import REGION,heldout
KEYS=["STATION","slot"]
def outside(d):
    w,e,s,n=REGION
    return ~(d.LONGITUDE.between(w,e)&d.LATITUDE.between(s,n))
def geography(d):
    return (np.floor((d.LATITUDE+90)/30).clip(upper=5).astype(int).astype(str)+":"+
            np.floor((d.LONGITUDE+180)/60).clip(upper=5).astype(int).astype(str))
def weights(d,balanced):
    if not balanced:return np.ones(len(d))
    # Equal total weight per occupied coarse geographic bin, then normalize
    # to mean one. No class weighting or weather-dependent bin selection.
    g=geography(d);w=1/g.map(g.value_counts()).to_numpy(float)
    return w/w.mean()
def fit(tr,ca,fs,balanced=False):
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,
        l2_regularization=5,early_stopping=False,random_state=12)
    m.fit(tr[fs],tr.fog,sample_weight=weights(tr,balanced))
    c=LogisticRegression(C=1.).fit(raw(m,ca,fs),ca.fog,sample_weight=weights(ca,balanced))
    return dict(model=m,calibrator=c,features=fs,balanced=balanced)
def panel(d):
    return dict(**counts(d),geographic_bins=int(geography(d).nunique()),
       high_elevation=int(d.ELEVATION.ge(500).sum()),high_elevation_fog=int((d.ELEVATION.ge(500)&d.fog.eq(1)).sum()))
def run(regional,globaltrain,regionaltest,globaltest,priorplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,g,b,c=(load(p,y) for p,y in [(regional,2024),(globaltrain,2024),(regionaltest,2020),(globaltest,2023)])
    plan=json.loads(pathlib.Path(priorplan).read_text())
    if plan["year"]!=2024 or not a.split.isin(["train","cal"]).all() or a.block.map(heldout).any():raise ValueError("regional fit roles")
    if not g.split.isin(["train","cal"]).all() or g.heldout_block.astype(bool).any():raise ValueError("global fit roles")
    # Preserve original regional date roles; discard any conflicting global
    # dates rather than silently allowing cross-source date leakage.
    date_roles=a.groupby("day").split.nunique()
    if date_roles.max()>1 or g.groupby("day").split.nunique().max()>1:raise ValueError("date leakage within source")
    reg_roles=a.groupby("day").split.first()
    forbidden_reg={str(x["id"]) for x in plan["sites"]}|set(a.STATION)
    g=g[outside(g)&~g.STATION.isin(forbidden_reg)].copy()
    conflict=g.day.isin(reg_roles.index)&g.day.map(reg_roles).ne(g.split)
    removed=int(conflict.sum());g=g[~conflict].copy()
    a["source_panel"]="regional";g["source_panel"]="global_outside"
    p=pd.concat([a,g],ignore_index=True)
    if p.duplicated(KEYS).any() or p.groupby("day").split.nunique().max()>1:raise ValueError("pooled leakage")
    forbidden=forbidden_reg|set(p.STATION)
    b=b[~b.STATION.isin(forbidden)&b.block.map(heldout)].copy()
    c=c[outside(c)&~c.STATION.isin(forbidden)].copy()
    if set(p.STATION)&(set(b.STATION)|set(c.STATION)):raise ValueError("test station overlap")
    report=dict(status="exploratory_geographically_diverse_weather_training",source_runs=[48977007071,48959971143,48979996982],
       global_added_rows=len(g),removed_conflicting_date_rows=removed,regional=panel(a),global_added=panel(g),
       test_2020=panel(b),test_2023=panel(c),regimes={})
    models={};predictions=[]
    for regime in ("day","night","twilight"):
        d=p[p.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
        tr=d[d.split.eq("train")];ca=d[d.split.eq("cal")]
        rt=tr[tr.source_panel.eq("regional")];rc=ca[ca.source_panel.eq("regional")]
        gt=tr[tr.source_panel.eq("global_outside")];gc=ca[ca.source_panel.eq("global_outside")]
        rr=dict(status="blocked_support",roles={k:panel(v) for k,v in [("regional_train",rt),("regional_cal",rc),("added_train",gt),("added_cal",gc),("pooled_train",tr),("pooled_cal",ca)]})
        report["regimes"][regime]=rr
        if not enough(rt,30) or not enough(rc,15) or not enough(tr,30) or not enough(ca,15):continue
        # Require actual added positive labels and bins in both roles;
        # avoid reporting a comparison with only extra negative records.
        if min(int(gt.fog.sum()),int(gc.fog.sum()))<5 or min(geography(gt).nunique(),geography(gc).nunique())<3:continue
        prev=float(rt.fog.mean());rr.update(status="evaluated",reference_prevalence=prev,panels={})
        bundle={}
        for f,fs in SETS.items():
            for name,t,z,bal in [("regional",rt,rc,False),("pooled",tr,ca,False),("balanced",tr,ca,True)]:
                bundle[name+"_"+f]=fit(t,z,fs,bal)
        models[regime]=bundle
        for name,parent in [("regional_2020",b),("outside_region_2023",c)]:
            te=parent[parent.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
            r=dict(counts=panel(te),passes_label_gate=enough(te,30),groups={},paired={})
            rr["panels"][name]=r
            if not len(te):continue
            for k,obj in bundle.items():te["p_"+k]=predict(obj,te)
            for label,v in [("all",te),("high_elevation",te[te.ELEVATION.ge(500)]),
              ("low_elevation",te[te.ELEVATION.lt(500)]),("direct",te[te.era5_lwc_at_2m.notna()]),
              ("missing_direct",te[te.era5_lwc_at_2m.isna()])]:
                r["groups"][label]=dict(counts=panel(v),models={k:dict(metrics=metrics(v.fog,v["p_"+k],prev),
                    calibration=calibration_diagnostics(v.fog,v["p_"+k])) for k in bundle} if len(v) else {})
            for f in SETS:
                for k in ("pooled","balanced"):
                    lhs="regional_"+f;rhs=k+"_"+f
                    r["paired"][lhs+"__"+rhs]={g:paired_delta(te,"p_"+lhs,"p_"+rhs,g) for g in ("day","STATION","transfer_block")}
            te["diagnostic_panel"]=name;predictions.append(te)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
        joblib.dump(dict(scope="exploratory weather-only geographically diverse 2024 fit/cal",models=models),out/"models.joblib")
    report["warning"]="2020 and 2023 already inspected; no test labels used to fit, but no untouched validation. Coarse geographic weights do not make the sample representative of land or climate. Brier reference fixed to regional train prevalence per regime. Training station exclusion based on IDs; unrecorded station aliases possible. No global/mountain probability release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","regionaltest","globaltest","priorplan","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.regionaltest,a.globaltest,a.priorplan,a.out)
