"""V0.61: matched 2024 fits, 2019 diagnostic of target-height cloud/liquid increment.

No 2018 labels or predictors read. Same rows, learner and calibration for
each feature set. Explicit sensitivity to two recovered training sites.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from kiri.extended_contact import POINT,KEYS
from kiri.paired_site_ranking import paired_site_auc
from kiri.transfer_decomposition import auc_parts,brier_parts
from scripts.extended_contact_benchmark import read
from scripts.weather_only_transfer import fit,predict
from scripts.geographic_augmentation import low_complexity_fit
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.surface_route_benchmark import R
from kiri.profile_features import THERMO
from scripts.weather_calibrate import metrics
from kiri.probability_diagnostics import calibration_diagnostics

# Absolute elevation and native height offset are available to all comparators.
# Lowest-level cloud and liquid establish a stronger control than saturation alone.
MET=R+THERMO[:3]+["ELEVATION"]
FEATURES={
    "meteorology":MET,
    "target_rh":MET+[POINT[0]],
    "lowest_condensate":MET+[POINT[0],"era5_lowest_cloud_fraction","era5_lowest_lwc"],
}
FEATURES["target_cloud"]=FEATURES["lowest_condensate"]+[POINT[1]]
FEATURES["target_liquid"]=FEATURES["target_cloud"]+[POINT[2]]
CONTRASTS=[("meteorology","target_rh"),("target_rh","lowest_condensate"),
    ("lowest_condensate","target_cloud"),("target_cloud","target_liquid"),
    ("lowest_condensate","target_liquid")]

def finite(d):
    cols=FEATURES["target_liquid"]
    if len(set(cols))!=len(cols):raise ValueError("duplicate feature")
    return np.isfinite(d[cols].to_numpy(float)).all(axis=1)

def describe(q,learner,prev,ref):
    r=dict(counts=counts(q),gate=enough(q,30),models={},paired={})
    if not len(q):return r
    for name in FEATURES:
        k=learner+"_"+name
        r["models"][name]=dict(metrics=metrics(q.fog,q[k],prev),
          reference_direct_metrics=metrics(q.fog,q[k],ref),
          rank=auc_parts(q,k,"STATION"),brier_parts=brier_parts(q,k,"STATION")[0],
          calibration=calibration_diagnostics(q.fog,q[k]))
    for a,b in CONTRASTS:
        pa,pb=learner+"_"+a,learner+"_"+b
        z=dict(within_station=paired_site_auc(q,pa,pb))
        if r["gate"]:z["brier"]={k:paired_delta(q,pa,pb,k) for k in ("day","STATION","support_block")}
        r["paired"][a+"__"+b]=z
    return r

def run(parent,out):
    parent=pathlib.Path(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((parent/"summary.json").read_text())
    if meta["status"]!="exploratory_extended_point_height_models":raise ValueError("V0.56 parent")
    d=read(parent/"training_support.csv.gz");e=read(parent/"predictions.csv.gz")
    for q,year in [(d,2024),(e,2019)]:
        if q.duplicated(KEYS).any() or not q.slot.dt.year.eq(year).all() or not q.fog.isin([0,1]).all():raise ValueError("panel identity")
        if not q.nominal_illumination.eq("night").all():raise ValueError("not nominal night")
    if len(d)!=16266 or len(e)!=13864 or set(d.STATION)&set(e.STATION) or d.groupby("day").split.nunique().max()!=1:raise ValueError("role identity")
    old=joblib.load(parent/"point_models.joblib")
    if old["features"]!=POINT:raise ValueError("point model drift")
    t=d[d.point_source.ne("unresolved")].copy();q=e[e.point_source.ne("unresolved")].copy()
    if len(t)!=4560 or len(q)!=3150 or int(q.fog.sum())!=127:raise ValueError("direct panel identity")
    for name in ("hgb","logistic"):
        if not np.allclose(predict(old["models"][name],q),q["p_new_"+name],atol=1e-10,rtol=0):raise ValueError("frozen score mismatch")
    # Complete case eligibility held fixed for ALL feature sets.
    n0=len(t);n1=len(q);t=t[finite(t)].copy();q=q[finite(q)].copy()
    if len(t)<.95*n0 or len(q)<.95*n1:raise ValueError("common feature support gate")
    original_ref=float(d.loc[d.split.eq("train")&d.training_source.eq("regional"),"fog"].mean())
    added_sites=set(d.loc[d.point_source.eq("recovered_upper36"),"STATION"])
    report=dict(status="exploratory_matched_physical_increment",source_run=49057253506,
        frozen_test_replay_rows=n1,feature_sets=FEATURES,common_train_rows=len(t),common_test_rows=len(q),
        recovered_source_sites=len(added_sites),recovered_source_ids=sorted(added_sites),scenarios={})
    models={};outputs=[]
    for design,source in [("all2024",t),("without_recovered_source_sites",t[~t.STATION.isin(added_sites)].copy())]:
        tr=source[source.split.eq("train")];ca=source[source.split.eq("cal")]
        r=dict(train=counts(tr),calibration=counts(ca),status="blocked_fit_support",learners={})
        report["scenarios"][design]=r
        if not enough(tr,30) or not enough(ca,15):continue
        r["status"]="evaluated";r["direct_reference"]=float(tr.fog.mean())
        z=q.copy();models[design]={}
        for name,fn in [("hgb",fit),("logistic",low_complexity_fit)]:
            models[design][name]={k:fn(tr,ca,cols) for k,cols in FEATURES.items()}
            for k,obj in models[design][name].items():z[name+"_"+k]=predict(obj,z)
            groups={"all_direct":z,"high1500":z[z.ELEVATION.ge(1500)],
                "lower18":z[z.point_source.eq("original_lower18")],
                "upper36_recovered":z[z.point_source.eq("recovered_upper36")]}
            r["learners"][name]={k:describe(g,name,original_ref,r["direct_reference"]) for k,g in groups.items()}
        outputs.append(z[KEYS+["fog","ELEVATION","point_source","support_block"]+[m+"_"+k for m in ("hgb","logistic") for k in FEATURES]].assign(design=design))
    if outputs:pd.concat(outputs,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    joblib.dump(dict(status=report["status"],models=models,features=FEATURES),out/"physical_increment_models.joblib")
    report["warning"]="2019 diagnostic reuse, not independent validation; no 2018 data read. All models share direct-height support and complete-case rows, fixed 2024 roles and learner hyperparameters. Lowest-level condensate included in controls before adding target-height cloud/liquid. No observed fog type or LWC truth. Paired within-station AUC only among mixed sites, bootstrap by sites conditional on fixed models. High-elevation positive-site gates retained; four recovered sites descriptive only. Removing all recovered-source sites tests concentration, not causal attribution. Site-mean Brier decomposition is conditional on observed matched times, not annual exposure. No model promotion or global probability release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    # Compact primary log; artifact retains all subgroup and contrast details.
    def compact(v):
        return dict(counts=v["counts"],gate=v["gate"],models={k:dict(auc=m["metrics"].get("roc_auc"),
            bss=m["metrics"].get("brier_skill"),within=m["rank"]["within_auc"],
            site_bias=m["brier_parts"]["group_mean_bias_squared"],site_rho=m["brier_parts"]["group_mean_rank_rho"]) for k,m in v["models"].items()},
            paired={k:w for k,w in v["paired"].items() if k=="lowest_condensate__target_liquid"})
    print(json.dumps(dict(status=report["status"],common_train_rows=len(t),common_test_rows=len(q),recovered_source_sites=len(added_sites),
        scenarios={k:dict(train=v["train"],calibration=v["calibration"],status=v["status"],learners={m:{g:compact(x) for g,x in y.items()} for m,y in v["learners"].items()}) for k,v in report["scenarios"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.parent,a.out)
