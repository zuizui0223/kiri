"""Paired exploratory comparison on reused V0.8 dates, not new external test."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.global_collocate import counts,enough,MODELS
from scripts.weather_calibrate import metrics
from kiri.profile_features import THERMO,COVER,LIQUID
BASE=MODELS["surface"]
SETS={"gfs_surface":BASE,"gfs_cloud_covers":MODELS["cloud"],"thermodynamic":BASE+THERMO,"thermo_plus_total_cover":BASE+THERMO+COVER,"thermo_plus_liquid_ice":BASE+THERMO+LIQUID,"full_profile":BASE+THERMO+COVER+LIQUID}
def paired_delta(te,one,two,draws=1000):
    days=sorted(te.day.unique())
    if len(days)<5:return None
    rng=np.random.default_rng(11);y=te.fog.to_numpy();p=te[one].to_numpy();q=te[two].to_numpy()
    delta=(p-y)**2-(q-y)**2;ids=[np.flatnonzero(te.day.to_numpy()==d) for d in days]
    vals=[float(delta[np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))])].mean()) for _ in range(draws)]
    return dict(brier_improvement=float(delta.mean()),date_bootstrap_95=np.quantile(vals,[.025,.975]).tolist(),bootstrap_note="date clusters only; reused test panel and spatial dependence")
def run(root,out,original):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(root.rglob("station_profile_pairs.csv.gz"))
    if len(paths)!=4:raise ValueError(f"expected four shards, got {len(paths)}")
    d=pd.concat([pd.read_csv(p,dtype={"STATION":str}) for p in paths],ignore_index=True);old=pd.read_csv(original,dtype={"STATION":str})
    for a in (d,old):
        a["slot"]=pd.to_datetime(a.slot,utc=True,errors="raise")
        if a.duplicated(["STATION","slot"]).any():raise ValueError("duplicate keys")
    observed=d.merge(old[["STATION","slot","fog"]],on=["STATION","slot"],how="left",validate="one_to_one",suffixes=("","_original"))
    if observed.fog_original.isna().any() or not (observed.fog==observed.fog_original).all():raise ValueError("label mismatch")
    d=d[d.era5_profile_ok.eq(True)].dropna(subset=BASE+["era5_lowest_temperature_K","era5_lowest_rh_water","era5_lowest_lwc","era5_lowest_cloud_fraction"]).copy()
    for f in set(sum(SETS.values(),[])):d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    tr=d[(d.split=="train")&~d.heldout_block];ca=d[(d.split=="cal")&~d.heldout_block];te=d[d.split=="test"].copy()
    roles={"train":tr,"cal":ca,"test":te,"test_unseen_block":te[te.heldout_block]}
    report=dict(status="blocked_insufficient_paired_support",original_rows=len(old),profile_rows=len(observed),paired_rows=len(d),
      roles={k:counts(v) for k,v in roles.items()},scope="visibility fog not liquid occupancy; reused V0.8 test; assimilation possible",
      feature_coverage={k:(float(d[k].notna().mean()) if len(d) else None) for k in THERMO+COVER+LIQUID})
    def save():
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if len(d)<.8*len(old) or not all(enough(x) for x in (tr,ca,te)):save();return
    report["status"]="exploratory_paired_vertical_profile_benchmark";report["models"]={};prev=float(tr.fog.mean());bins=[]
    for name,f in SETS.items():
        used=[k for k in f if tr[k].notna().any() and tr[k].nunique(dropna=True)>1]
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,early_stopping=False,random_state=12)
        m.fit(tr[used],tr.fog)
        def raw(x):return logit(np.clip(m.predict_proba(x[used])[:,1],1e-6,1-1e-6)).reshape(-1,1)
        cal=LogisticRegression(C=1.).fit(raw(ca),ca.fog);p=cal.predict_proba(raw(te))[:,1];te["p_"+name]=p
        groups={"all_test_dates":np.ones(len(te),bool),"unseen_date_and_block":te.heldout_block.to_numpy(),"large_model_upper_cover":te.upper_cover_regime.eq("large_model_upper_cover").to_numpy(),"small_model_upper_cover":te.upper_cover_regime.eq("small_model_upper_cover").to_numpy()}
        report["models"][name]={"features_used":used,"metrics":{g:metrics(te.fog.to_numpy()[mask],p[mask],prev) for g,mask in groups.items()}}
        for g,mask in groups.items():
            for lo,hi in zip([0,.01,.025,.05,.1,.2,.5],[.01,.025,.05,.1,.2,.5,1]):
                z=mask&(p>=lo)&((p<hi) if hi<1 else (p<=hi))
                if z.any():bins.append(dict(model=name,group=g,lo=lo,hi=hi,n=int(z.sum()),mean_p=float(p[z].mean()),observed=float(te.fog.to_numpy()[z].mean())))
    comparisons=[("gfs_surface","thermodynamic"),("thermodynamic","thermo_plus_total_cover"),("thermodynamic","thermo_plus_liquid_ice"),("thermo_plus_total_cover","full_profile")]
    report["paired_comparisons"]={a+"__"+b:paired_delta(te,"p_"+a,"p_"+b) for a,b in comparisons}
    te.to_csv(out/"heldout_predictions.csv.gz",index=False);pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False);save()
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--root",required=True);a.add_argument("--original",required=True);a.add_argument("--out",required=True)
    p=a.parse_args();run(p.root,p.out,p.original)
