"""V0.39: remove satellite geometry/support from surface visibility model.
Fit/calibrate 2024 only. Reuse already-inspected 2020/2023 data for transfer
diagnostics; never fit to either test panel. Not a global release gate.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.surface_route_benchmark import S,R
from kiri.profile_features import THERMO,COVER,LIQUID
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from scripts.satellite_subgrid_audit import solar_regime
from scripts.satellite_station_panel import REGION,heldout
from kiri.probability_diagnostics import calibration_diagnostics
KEYS=["STATION","slot"]
SETS={"surface":S,"thermo_cover":R+THERMO+COVER,"full_weather":R+THERMO+COVER+LIQUID}
REQ=R+THERMO[:3]+[COVER[0]]
def load(path,year):
    d=pd.read_csv(path,dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(year).all() or not d.fog.isin([0,1]).all():raise ValueError("wrong pinned panel")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    for k in set(sum(SETS.values(),[])):d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d["nominal_illumination"]=solar_regime(d)
    d["transfer_block"]=[f"{int(np.floor(x/2))}:{int(np.floor(y/2))}" for x,y in zip(d.LONGITUDE,d.LATITUDE)]
    return d
def raw(m,d,fs):
    return logit(np.clip(m.predict_proba(d[fs])[:,1],1e-6,1-1e-6)).reshape(-1,1)
def fit(tr,ca,fs):
    m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=5,
      early_stopping=False,random_state=12).fit(tr[fs],tr.fog)
    c=LogisticRegression(C=1.).fit(raw(m,ca,fs),ca.fog)
    return dict(model=m,calibrator=c,features=fs)
def predict(obj,d):
    return obj["calibrator"].predict_proba(raw(obj["model"],d,obj["features"]))[:,1]
def assess(d,models,prev):
    r=dict(counts=counts(d),passes_label_gate=enough(d,30),models={})
    for k in models:
        p=d["p_"+k]
        r["models"][k]=dict(metrics=metrics(d.fog,p,prev),calibration=calibration_diagnostics(d.fog,p)) if len(d) else {"metrics":{"n":0}}
    return r
def run(train,trainplan,regional,globaltest,previous,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,b,c=(load(p,y) for p,y in [(train,2024),(regional,2020),(globaltest,2023)])
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong train plan")
    forbidden={str(x["id"]) for x in plan["sites"]}|set(a.STATION)
    if not a.split.isin(["train","cal"]).all() or a.block.map(heldout).any() or a.groupby("day").split.nunique().max()>1:raise ValueError("train/cal leakage")
    if set(b.STATION)&forbidden or not b.block.map(heldout).all():raise ValueError("wrong regional test")
    w,e,s,n=REGION
    outside=~(c.LONGITUDE.between(w,e)&c.LATITUDE.between(s,n))
    ext=c[outside&~c.STATION.isin(forbidden)].copy()
    prev=pd.read_csv(previous,dtype={"STATION":str},usecols=KEYS+["fog","evaluation_regime","p_era5"])
    prev.slot=pd.to_datetime(prev.slot,utc=True,errors="raise")
    if prev.duplicated(KEYS).any() or not prev.slot.dt.year.eq(2020).all():raise ValueError("wrong prior prediction keys")
    b=b.merge(prev,on=KEYS,how="left",validate="one_to_one",suffixes=("","_prior"))
    ok=b.fog_prior.notna()
    if not b.loc[ok,"fog"].eq(b.loc[ok,"fog_prior"]).all():raise ValueError("prior label mismatch")
    report=dict(status="exploratory_weather_only_geographic_transfer",source_train_run=48977007071,
      regional_test_run=48979996982,global_test_run=48959971143,train_parent_rows=len(a),regional_parent_rows=len(b),
      global_parent_rows=len(c),outside_region_new_station_rows=len(ext),regimes={})
    models={};rows=[]
    for regime in ("day","night","twilight"):
        tr=a[a.split.eq("train")&a.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
        ca=a[a.split.eq("cal")&a.nominal_illumination.eq(regime)].dropna(subset=REQ).copy()
        rr=dict(status="blocked_train_cal_support",train=counts(tr),cal=counts(ca))
        report["regimes"][regime]=rr
        if not enough(tr,30) or not enough(ca,15):continue
        prev_rate=float(tr.fog.mean());bundle={name:fit(tr,ca,fs) for name,fs in SETS.items()}
        models[regime]=bundle
        rr.update(status="fit_cal_only_and_reused_external_diagnostics",training_prevalence=prev_rate,panels={})
        for name,parent in [("regional_2020",b),("outside_region_2023",ext)]:
            q=parent[parent.nominal_illumination.eq(regime)].copy()
            te=q.dropna(subset=REQ).copy()
            p=dict(parent=counts(q),supported=counts(te),coverage=len(te)/len(q) if len(q) else None,groups={})
            rr["panels"][name]=p
            for k,obj in bundle.items():
                te["p_"+k]=predict(obj,te) if len(te) else np.array([],float)
            groups={"all_weather_supported":te,"explicit_weather_code":te[te.weather_code_available.eq(True)],
                "elevation_ge500":te[te.ELEVATION.ge(500)],"elevation_lt500":te[te.ELEVATION.lt(500)],
                "direct_profile":te[te.era5_lwc_at_2m.notna()],"missing_direct_profile":te[te.era5_lwc_at_2m.isna()]}
            if name=="regional_2020":
                common=te[te.p_era5.notna()&te.evaluation_regime.eq(regime)].copy()
                groups["prior_satellite_common_support"]=common
                groups["outside_prior_satellite_support"]=te[te.p_era5.isna()].copy()
                p["comparison_to_original_ERA5_on_identical_rows"]={}
                if len(common):
                    p["comparison_to_original_ERA5_on_identical_rows"]["original"]=metrics(common.fog,common.p_era5,prev_rate)
                    for k in bundle:
                        p["comparison_to_original_ERA5_on_identical_rows"][k]=dict(metrics=metrics(common.fog,common["p_"+k],prev_rate),
                            paired_gain={g:paired_delta(common,"p_era5","p_"+k,g) for g in ("day","STATION","transfer_block")})
            else:
                # Coarse geographic bins, not continent assignment.
                for label,v in te.groupby([np.floor((te.LATITUDE+90)/30),np.floor((te.LONGITUDE+180)/60)]):
                    groups["latlon_stratum_"+"_".join(str(int(x)) for x in label)]=v
            for g,v in groups.items():p["groups"][g]=assess(v,bundle,prev_rate)
            te["diagnostic_panel"]=name;rows.append(te)
    if rows:
        pd.concat(rows,ignore_index=True).to_csv(out/"weather_only_predictions.csv.gz",index=False)
        joblib.dump(dict(scope="2024 regional fit/cal only; not globally validated",models=models),out/"weather_only_models.joblib")
    report["warning"]="No satellite required for these models. 2020 and 2023 outcomes already inspected in earlier versions, so this is exploratory transfer, not a fresh confirmation. Station conditional visibility target; no all-weather labels, no land-area prevalence, no mountain or 90m skill. Separate support/label gates, no model selection or calibration from test panels."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("train","trainplan","regional","globaltest","previous","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.train,a.trainplan,a.regional,a.globaltest,a.previous,a.out)
