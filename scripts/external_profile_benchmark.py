"""Frozen 2024 training/calibration -> entirely new 2023 stations and dates.
No GFS features: same ERA5-only predictor definitions at both years.
Surface visibility labels are NOT a 3D liquid occupancy reference.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.weather_calibrate import metrics
from kiri.profile_features import THERMO,COVER,LIQUID
import joblib
FEATURES={"lowest_level_thermo":THERMO[:3],"vertical_thermo":THERMO,
    "vertical_thermo_cover":THERMO+COVER,"vertical_thermo_phase":THERMO+LIQUID,
    "full_vertical":THERMO+COVER+LIQUID}
REQ=["era5_lowest_temperature_K","era5_lowest_rh_water","era5_lowest_height_offset_m","era5_lowest_lwc","era5_lowest_cloud_fraction"]
def read(root):
    p=sorted(pathlib.Path(root).rglob("station_profile_pairs.csv.gz"))
    if len(p)!=4:raise ValueError(f"expected four profile shards, got {len(p)}")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in p],ignore_index=True)
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station-time")
    return d
def supported(d):
    d=d[d.fog.isin([0,1])&d.era5_profile_ok.eq(True)].copy()
    for k in set(THERMO+COVER+LIQUID):d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    return d.dropna(subset=REQ)
def counts(d):
    p=d[d.fog==1]
    return dict(n=len(d),fog=len(p),nonfog=int((d.fog==0).sum()),sites=int(d.STATION.nunique()),
        positive_sites=int(p.STATION.nunique()),days=int(d.day.nunique()),positive_days=int(p.day.nunique()))
def enough(d,n):
    c=counts(d);return c["fog"]>=n and c["nonfog"]>=n and c["positive_sites"]>=5 and c["positive_days"]>=5
def paired_delta(d,pa,pb,group,draws=1000):
    y=d.fog.to_numpy();delta=(d[pa].to_numpy()-y)**2-(d[pb].to_numpy()-y)**2
    keys=d[group].to_numpy();clusters=np.unique(keys)
    if len(clusters)<5:return None
    ids=[np.flatnonzero(keys==k) for k in clusters];rng=np.random.default_rng(131)
    vals=[float(delta[np.concatenate([ids[j] for j in rng.integers(0,len(ids),len(ids))])].mean()) for _ in range(draws)]
    return dict(brier_improvement=float(delta.mean()),cluster_count=len(ids),bootstrap_95=np.quantile(vals,[.025,.975]).tolist())
def run(trainroot,testroot,original,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    source=read(trainroot);external=read(testroot)
    labels=pd.read_csv(original,dtype={"STATION":str})
    labels["slot"]=pd.to_datetime(labels.slot,utc=True,errors="raise")
    if labels.duplicated(["STATION","slot"]).any():raise ValueError("duplicate label panel")
    paired=external.merge(labels[["STATION","slot","fog"]],on=["STATION","slot"],how="left",validate="one_to_one",suffixes=("","_observed"))
    if paired.fog_observed.isna().any() or not (paired.fog==paired.fog_observed).all():raise ValueError("external label mismatch")
    if set(source.STATION)&set(external.STATION):raise ValueError("station overlap")
    if not (source.slot.dt.year==2024).all() or not (external.slot.dt.year==2023).all():raise ValueError("wrong years")
    d=supported(source);te=supported(external)
    tr=d[(d.split=="train")&~d.heldout_block].copy();ca=d[(d.split=="cal")&~d.heldout_block].copy()
    known=set(zip(pd.concat([tr,ca]).era5_native_lat,pd.concat([tr,ca]).era5_native_lon))
    te["unseen_native_column"]=[(a,b) not in known for a,b in zip(te.era5_native_lat,te.era5_native_lon)]
    groups={"all_2023_new_stations":np.ones(len(te),bool),"new_native_column":te.unseen_native_column.to_numpy(),
            "station_elevation_ge500m":te.ELEVATION.ge(500).to_numpy(),"station_elevation_lt500m":te.ELEVATION.lt(500).to_numpy(),
            "direct_height_supported":te.era5_lwc_at_2m.notna().to_numpy(),"direct_height_missing":te.era5_lwc_at_2m.isna().to_numpy()}
    report=dict(status="blocked_insufficient_external_support",source_2024_rows=len(source),external_labelled_rows=len(labels),
        external_profile_rows=len(external),external_supported_rows=len(te),roles={"train":counts(tr),"cal":counts(ca),"external":counts(te)},
        groups={k:counts(te.loc[v]) for k,v in groups.items()},
        scope="external station/year visibility evaluation; not independently observed liquid occupancy or mountain canopy validation",
        assimilation_warning="ERA5 reanalysis can assimilate observations; independent ML holdout is not independent instrument assimilation")
    def save():
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if len(te)<.8*len(labels) or not enough(tr,30) or not enough(ca,15) or not enough(te,30):
        save();return
    report["status"]="frozen_external_station_year_visibility_benchmark";report["models"]={}
    prev=float(tr.fog.mean());report["training_prevalence"]=prev;models={};bins=[]
    for name,f in FEATURES.items():
        used=[k for k in f if tr[k].notna().any() and tr[k].nunique(dropna=True)>1]
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,early_stopping=False,random_state=12)
        m.fit(tr[used],tr.fog)
        def raw(a):return logit(np.clip(m.predict_proba(a[used])[:,1],1e-6,1-1e-6)).reshape(-1,1)
        cal=LogisticRegression(C=1.).fit(raw(ca),ca.fog);p=cal.predict_proba(raw(te))[:,1];te["p_"+name]=p
        report["models"][name]={"features":used,"metrics":{g:metrics(te.fog.to_numpy()[mask],p[mask],prev) for g,mask in groups.items()}}
        for g,mask in groups.items():
            for lo,hi in zip([0,.005,.01,.025,.05,.1,.2,.5],[.005,.01,.025,.05,.1,.2,.5,1]):
                z=mask&(p>=lo)&((p<hi) if hi<1 else (p<=hi))
                if z.any():bins.append(dict(model=name,group=g,lo=lo,hi=hi,n=int(z.sum()),mean_p=float(p[z].mean()),observed=float(te.fog.to_numpy()[z].mean())))
        models[name]={"model":m,"calibrator":cal,"features":used}
    pairs=[("lowest_level_thermo","vertical_thermo"),("vertical_thermo","vertical_thermo_phase"),("vertical_thermo_cover","full_vertical")]
    report["paired_comparisons"]={a+"__"+b:{g:paired_delta(te,"p_"+a,"p_"+b,g) for g in ("day","STATION")} for a,b in pairs}
    report["bootstrap_note"]="separate date- and station-cluster sensitivity intervals; neither alone accounts for crossed dependence"
    te.to_csv(out/"external_predictions.csv.gz",index=False);pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
    joblib.dump({"scope":"visibility_at_station_only_not_liquid_occupancy_or_fine_terrain_map","models":models},out/"visibility_models.joblib")
    save()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--trainroot",required=True);p.add_argument("--testroot",required=True);p.add_argument("--original",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.trainroot,a.testroot,a.original,a.out)
