"""Exploratory reuse of 2023 panel, training/calibration exclusively on 2024.
Surface visibility target only. Compare identical rows; no 90m release."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.weather_calibrate import metrics
from scripts.external_profile_benchmark import counts,enough,paired_delta
from kiri.profile_features import THERMO,COVER,LIQUID
S=["surface_t_K","surface_depression_K","wind10_ms","solar_hour_sin","solar_hour_cos"]
R=S+["height_offset_m","stability_proxy_K"]
FEATURES={"surface":S,"surface_regime":R,"vertical_only":THERMO+COVER,
          "surface_vertical":R+THERMO+COVER,"surface_vertical_phase":R+THERMO+COVER+LIQUID}
def run(train,test,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,b=(pd.read_csv(p,dtype={"STATION":str}) for p in (train,test))
    for d,y in [(a,2024),(b,2023)]:
        d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
        if not d.slot.dt.year.eq(y).all() or d.duplicated(["STATION","slot"]).any():raise ValueError("wrong panel")
    if set(a.STATION)&set(b.STATION):raise ValueError("station overlap")
    for d in (a,b):
        for f in set(sum(FEATURES.values(),[])):d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    required=R+THERMO[:3]+["era5_lowest_cloud_fraction"]
    a=a.dropna(subset=required);te=b.dropna(subset=required).copy()
    tr=a[a.split=="train"];ca=a[a.split=="cal"]
    report=dict(status="blocked_support",train=counts(tr),cal=counts(ca),test=counts(te),input_test_rows=len(b),
        scope="reused 2023 panel; not independent confirmation, station visibility only")
    def save():
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if len(te)<.8*len(b) or not enough(tr,30) or not enough(ca,15) or not enough(te,30):save();return
    prev=float(tr.fog.mean());groups={"all":np.ones(len(te),bool),"direct_profile":te.era5_lwc_at_2m.notna().to_numpy(),
        "missing_direct_profile":te.era5_lwc_at_2m.isna().to_numpy(),
        "below_lowest_center":te.height_offset_m.lt(-30).to_numpy(),
        "elevation_ge500":te.ELEVATION.ge(500).to_numpy(),"elevation_lt500":te.ELEVATION.lt(500).to_numpy()}
    report.update(status="exploratory_surface_route_benchmark",models={},training_prevalence=prev,groups={k:counts(te.loc[m]) for k,m in groups.items()})
    for name,f in FEATURES.items():
        used=[k for k in f if tr[k].notna().any() and tr[k].nunique(dropna=True)>1]
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,early_stopping=False,random_state=12).fit(tr[used],tr.fog)
        def raw(x):return logit(np.clip(model.predict_proba(x[used])[:,1],1e-6,1-1e-6)).reshape(-1,1)
        cal=LogisticRegression(C=1.).fit(raw(ca),ca.fog);te["p_"+name]=cal.predict_proba(raw(te))[:,1]
        report["models"][name]={"features":used,"metrics":{g:metrics(te.fog.to_numpy()[m],te["p_"+name].to_numpy()[m],prev) for g,m in groups.items()}}
    # Routing is a fixed hypothesis, not inferred physical mechanism.
    te["p_routed"]=np.where(te.era5_lwc_at_2m.notna(),te.p_surface_vertical,te.p_surface_regime)
    report["models"]["routed"]={"metrics":{g:metrics(te.fog.to_numpy()[m],te.p_routed.to_numpy()[m],prev) for g,m in groups.items()}}
    report["paired_comparisons"]={a+"__"+b:{g:paired_delta(te,"p_"+a,"p_"+b,g) for g in ("day","STATION")} for a,b in [("surface","surface_regime"),("surface_regime","surface_vertical"),("surface_vertical","surface_vertical_phase"),("surface_vertical","routed")]}
    te.to_csv(out/"predictions.csv.gz",index=False);save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--train",required=True);p.add_argument("--test",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.train,a.test,a.out)
