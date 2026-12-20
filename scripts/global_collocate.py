"""Fixed-date global GFS weather-only visibility benchmark, not 3D occupancy.
Uses the exact V0.7 station archive; no event-dependent sampling."""
import argparse,datetime as dt,hashlib,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.global_profile import field
from scripts.japan_weather_pilot import get,GFS
from scripts.weather_calibrate import metrics

FIELDS={"t2m":("TMP","2 m above ground"),"d2m":("DPT","2 m above ground"),
 "u10m":("UGRD","10 m above ground"),"v10m":("VGRD","10 m above ground"),
 "surface_z":("HGT","surface"),"low_cover":("LCDC","low cloud layer"),
 "mid_cover":("MCDC","middle cloud layer"),"high_cover":("HCDC","high cloud layer"),
 "nwp_visibility":("VIS","surface")}
MODELS={"surface":["t2m","depression","wind","surface_z","station_minus_model_z"],
 "cloud":["t2m","depression","wind","surface_z","station_minus_model_z","low_cover","mid_cover","high_cover"],
 "nwp_visibility":["nwp_visibility"],
 "cloud_and_nwp_visibility":["t2m","depression","wind","surface_z","station_minus_model_z","low_cover","mid_cover","high_cover","nwp_visibility"]}

def spatial_block(lon,lat):
    return f"{int(np.floor((lat+90)/15))}:{int(np.floor((lon+180)/30))}"
def holdout(block):return int(hashlib.sha256(("kiri-v08:"+block).encode()).hexdigest()[:8],16)%4==0
def raw(m,d,f):return logit(np.clip(m.predict_proba(d[f])[:,1],1e-6,1-1e-6)).reshape(-1,1)
def counts(d):
    p=d[d.fog==1]
    return dict(n=len(d),positives=len(p),negatives=int((d.fog==0).sum()),
        positive_sites=int(p.STATION.nunique()),positive_days=int(p.day.nunique()),
        sites=int(d.STATION.nunique()),days=int(d.day.nunique()))
def enough(d):
    c=counts(d)
    return c["positives"]>=10 and c["negatives"]>=10 and c["positive_sites"]>=3 and c["positive_days"]>=3

def run(csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(csv,dtype={"STATION":str})
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="coerce")
    d=d[d.fog.isin([0,1])&d.slot.notna()].copy()
    # Remove conflicting duplicate station-time labels; no outcome-dependent retention.
    conflicts=d.groupby(["STATION","slot"]).fog.transform("nunique")>1
    d=d[~conflicts].sort_values("offset_minutes").drop_duplicates(["STATION","slot"])
    site=d.groupby("STATION")[["LONGITUDE","LATITUDE"]].median()
    site["block"]=[spatial_block(x,y) for x,y in zip(site.LONGITUDE,site.LATITUDE)]
    d["block"]=d.STATION.map(site.block)
    d["heldout_block"]=d.block.map(holdout)
    days=pd.date_range("2024-01-02","2024-12-31",freq="7D",tz="UTC")
    slots=[(day+pd.Timedelta(hours=h),("train","train","cal","test")[i%4])
           for i,day in enumerate(days) for h in (0,6,12,18)]
    planned=pd.DataFrame({"slot":[t for t,s in slots],"split":[s for t,s in slots]})
    d=d.merge(planned,on="slot",how="inner");d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d.to_csv(out/"planned_labelled_matches.csv.gz",index=False)
    ledgers=[];rows=[]
    for t,split in slots:
        q=d[d.slot==t].copy()
        record=dict(slot=t.isoformat(),split=split,labels=len(q),positives=int((q.fog==1).sum()),fields={})
        if q.empty:record["status"]="no_labelled_reports"
        else:
            init=t-dt.timedelta(hours=6)
            url=f"{GFS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.0p25.f006"
            record["source"]=url
            try:
                idx=[v.split(":") for v in get(url+".idx").text.splitlines() if v.strip()]
                for k,target in FIELDS.items():
                    try:
                        q[k],record["fields"][k]=field(url,idx,target,q.LONGITUDE.to_numpy(),q.LATITUDE.to_numpy())
                    except ValueError as exc:
                        if k not in {"low_cover","mid_cover","high_cover","nwp_visibility"}:raise
                        q[k]=np.nan;record["fields"][k]={"error":repr(exc)}
                q["depression"]=q.t2m-q.d2m
                q["wind"]=np.hypot(q.u10m,q.v10m)
                q["station_minus_model_z"]=q.ELEVATION-q.surface_z
                for k in ["low_cover","mid_cover","high_cover"]:q.loc[~q[k].between(0,100),k]=np.nan
                q.loc[~q.nwp_visibility.between(0,200000),"nwp_visibility"]=np.nan
                # Modeled upper-cover regimes, not an observed optical obstruction.
                q["upper_cover"]=q[["mid_cover","high_cover"]].max(axis=1,skipna=False)
                q["upper_cover_regime"]=np.select([q.upper_cover>=80,q.upper_cover<=20],
                    ["large_model_upper_cover","small_model_upper_cover"],"unresolved")
                rows.append(q);record["status"]="ok"
            except Exception as e:record.update(status="failed",error=repr(e))
        ledgers.append(record)
        (out/"ledger.json").write_text(json.dumps(ledgers,indent=2))
        print(json.dumps({k:v for k,v in record.items() if k!="fields"}),flush=True)
    if not rows:raise RuntimeError("no GFS collocations")
    d=pd.concat(rows,ignore_index=True)
    d.to_csv(out/"collocations.csv.gz",index=False)
    # Common complete near-surface support for all models; explicit model-feature gates below.
    d=d.dropna(subset=MODELS["surface"]).copy()
    tr=d[(d.split=="train")&~d.heldout_block]
    ca=d[(d.split=="cal")&~d.heldout_block]
    te=d[d.split=="test"].copy()
    roles={"train":tr,"cal":ca,"test":te,"test_unseen_block":te[te.heldout_block]}
    n_ok=sum(x["status"]=="ok" for x in ledgers);n_attempted=sum(x["labels"]>0 for x in ledgers)
    report=dict(status="blocked_insufficient_label_or_acquisition_support",
         planned_slots=len(slots),attempted_slots=n_attempted,success_slots=n_ok,
         roles={k:counts(v) for k,v in roles.items()},model_scope="surface_visibility_not_liquid_occupancy",
         upper_cover_regime="model_proxy_not_observed_obstruction")
    def save():
        (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
    if n_ok<.8*n_attempted or not all(enough(x) for x in (tr,ca,te)):save();return
    prevalence=float(tr.fog.mean());report["status"]="exploratory_independent_date_global_weather_benchmark"
    report["models"]={};report["train_prevalence"]=prevalence;bins=[];models={}
    for name,f in MODELS.items():
        cover={role:float(x[f].notna().mean().min()) for role,x in (("train",tr),("cal",ca),("test",te))}
        if min(cover.values())<.8:
            report["models"][name]={"status":"blocked_feature_coverage","coverage":cover};continue
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,
                    l2_regularization=5,early_stopping=False,random_state=12)
        m.fit(tr[f],tr.fog)
        cal=LogisticRegression(C=1.).fit(raw(m,ca,f),ca.fog)
        p=cal.predict_proba(raw(m,te,f))[:,1];te["p_"+name]=p
        groups={"all_test_dates":np.ones(len(te),bool),"unseen_date_and_block":te.heldout_block.to_numpy(),
                "large_model_upper_cover":te.upper_cover_regime.eq("large_model_upper_cover").to_numpy(),
                "small_model_upper_cover":te.upper_cover_regime.eq("small_model_upper_cover").to_numpy(),
                "unresolved_model_upper_cover":te.upper_cover_regime.eq("unresolved").to_numpy()}
        report["models"][name]={"feature_coverage":cover,"metrics":{k:metrics(te.fog.to_numpy()[g],p[g],prevalence) for k,g in groups.items()}}
        for k,g in groups.items():
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                use=g&(p>=lo)&((p<hi) if hi<1 else (p<=hi))
                if use.any():bins.append(dict(model=name,group=k,lo=lo,hi=hi,n=int(use.sum()),
                    mean_p=float(p[use].mean()),observed=float(te.fog.to_numpy()[use].mean())))
        models[name]={"model":m,"calibrator":cal,"features":f}
    te.to_csv(out/"heldout_predictions.csv.gz",index=False)
    pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
    joblib.dump({"scope":"exploratory_global_station_visibility_not_mountain_or_3D","models":models},out/"station_baselines.joblib")
    save()
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("csv");a.add_argument("--out",required=True);q=a.parse_args();run(q.csv,q.out)
