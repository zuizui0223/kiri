"""V0.40: diagnose cross-region probability transfer with a fixed 2x2 design.

Uses previously inspected 2020/2023 evaluations: exploratory, no new
independent confirmation. Fit and calibration use only 2024 records.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scripts.weather_only_transfer import load,fit,predict,SETS,REQ
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from scripts.satellite_station_panel import REGION,heldout
from kiri.probability_diagnostics import calibration_diagnostics,reliability
KEYS=["STATION","slot"]
FEATURES=SETS["full_weather"]

def outside(d):
    w,e,s,n=REGION
    return ~(d.LONGITUDE.between(w,e)&d.LATITUDE.between(s,n))

def combine(regional,global2024):
    """Preserve 2024 regional roles; align date roles in the extra panel."""
    a=regional.copy();g=global2024.copy()
    if not a.split.isin(["train","cal"]).all() or a.groupby("day").split.nunique().max()>1:
        raise ValueError("regional split leakage")
    if not g.split.isin(["train","cal"]).all() or g.groupby("day").split.nunique().max()>1:
        raise ValueError("global split leakage")
    if not a.slot.dt.year.eq(2024).all() or not g.slot.dt.year.eq(2024).all():
        raise ValueError("fit years")
    if a.block.map(heldout).any():
        raise ValueError("regional heldout block in training")
    g=g[outside(g)&~g.STATION.isin(a.STATION)].copy()
    roles=a.drop_duplicates("day").set_index("day").split
    target=g.day.map(roles)
    changed=int((target.notna()&target.ne(g.split)).sum())
    g["split"]=target.where(target.notna(),g.split)
    a["training_source"]="regional";g["training_source"]="outside"
    both=pd.concat([a,g],ignore_index=True)
    if both.duplicated(KEYS).any() or both.groupby("day").split.nunique().max()>1:
        raise ValueError("combined split leakage")
    return a,g,both,changed

def low_complexity_fit(tr,ca,features):
    # Same features; only model form differs. The missingness indicators
    # preserve missing-vs-observed distinctions without extrapolating profiles.
    m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True,keep_empty_features=True),
                    StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=12))
    m.fit(tr[features],tr.fog)
    def raw(d):return logit(np.clip(m.predict_proba(d[features])[:,1],1e-6,1-1e-6)).reshape(-1,1)
    c=LogisticRegression(C=1.).fit(raw(ca),ca.fog)
    return dict(model=m,calibrator=c,features=features)

def extra_support(q):
    c=counts(q)
    return c["fog"]>=5 and c["nonfog"]>=5 and c["positive_sites"]>=3 and c["positive_days"]>=3

def score(d,model_names,prev):
    r=dict(counts=counts(d),passes_label_gate=enough(d,30),models={})
    if not len(d):return r
    for name in model_names:
        p=d["p_"+name]
        r["models"][name]=dict(metrics=metrics(d.fog,p,prev),calibration=calibration_diagnostics(d.fog,p))
    return r

def run(regional,globaltrain,trainplan,regionaltest,globaltest,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a=load(regional,2024);g=load(globaltrain,2024);b=load(regionaltest,2020);c=load(globaltest,2023)
    plan=json.loads(pathlib.Path(trainplan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong regional training plan")
    forbidden={str(x["id"]) for x in plan["sites"]}
    if not set(a.STATION)<=forbidden:raise ValueError("regional training station not in plan")
    g=g[~g.STATION.isin(forbidden)].copy()
    a,g,combined,changed=combine(a,g)
    train_ids=set(combined.STATION)|forbidden
    if set(b.STATION)&train_ids or not b.block.map(heldout).all():
        raise ValueError("regional evaluation overlap")
    external=c[outside(c)&~c.STATION.isin(train_ids)].copy()
    if set(external.STATION)&train_ids:raise ValueError("external evaluation overlap")
    report=dict(status="exploratory_geographic_augmentation_complexity_factorial",
                train_year=2024,regional_train_rows=len(a),outside_train_cal_rows=len(g),
                changed_global_date_role_rows=changed,regional_test_rows=len(b),
                outside_test_rows=len(external),excluded_outside_test_training_ids=int((outside(c)&c.STATION.isin(train_ids)).sum()),
                regimes={})
    models={};predictions=[];bins=[]
    for regime in ("day","night","twilight"):
        aa=a[a.nominal_illumination.eq(regime)].dropna(subset=REQ)
        gg=g[g.nominal_illumination.eq(regime)].dropna(subset=REQ)
        cc=combined[combined.nominal_illumination.eq(regime)].dropna(subset=REQ)
        tr=aa[aa.split.eq("train")];ca=aa[aa.split.eq("cal")]
        ex_tr=gg[gg.split.eq("train")];ex_ca=gg[gg.split.eq("cal")]
        aug_tr=cc[cc.split.eq("train")];aug_ca=cc[cc.split.eq("cal")]
        rr=dict(status="blocked_regional_fit",regional_train=counts(tr),regional_cal=counts(ca),
                outside_train=counts(ex_tr),outside_cal=counts(ex_ca),
                augmented_train=counts(aug_tr),augmented_cal=counts(aug_ca))
        report["regimes"][regime]=rr
        if not enough(tr,30) or not enough(ca,15):continue
        # The original regional prevalence is a common reference for every model.
        prev=float(tr.fog.mean())
        mm={"regional_hgb":fit(tr,ca,FEATURES),"regional_logistic":low_complexity_fit(tr,ca,FEATURES)}
        rr["augmentation_passes_support"]=extra_support(ex_tr) and extra_support(ex_ca)
        if rr["augmentation_passes_support"]:
            mm["augmented_hgb"]=fit(aug_tr,aug_ca,FEATURES)
            mm["augmented_logistic"]=low_complexity_fit(aug_tr,aug_ca,FEATURES)
        models[regime]=mm
        rr.update(status="evaluated_reused_panels",reference_train_prevalence=prev,panels={})
        for name,parent in [("regional_2020",b),("outside_region_2023",external)]:
            p0=parent[parent.nominal_illumination.eq(regime)]
            te=p0.dropna(subset=REQ).copy()
            pp=dict(parent=counts(p0),supported=counts(te),coverage=len(te)/len(p0) if len(p0) else None,
                    groups={},paired_brier_improvement={})
            rr["panels"][name]=pp
            for n,obj in mm.items():te["p_"+n]=predict(obj,te) if len(te) else np.array([],float)
            groups={"all":te,"elevation_ge500":te[te.ELEVATION.ge(500)],"elevation_lt500":te[te.ELEVATION.lt(500)],
                    "explicit_weather_code":te[te.weather_code_available.eq(True)]}
            pp["groups"]={k:score(v,mm,prev) for k,v in groups.items()}
            if not len(te):continue
            contrasts=[("regional_hgb","regional_logistic")]
            if "augmented_hgb" in mm:
                contrasts.extend([("regional_hgb","augmented_hgb"),("regional_logistic","augmented_logistic"),
                                  ("augmented_hgb","augmented_logistic")])
            for x,y in contrasts:
                pp["paired_brier_improvement"][x+"__"+y]={k:paired_delta(te,"p_"+x,"p_"+y,k) for k in ("day","STATION","transfer_block")}
            for n in mm:
                for z in reliability(te.fog,te["p_"+n]):bins.append(dict(regime=regime,panel=name,model=n,**z))
            te["diagnostic_panel"]=name;te["diagnostic_regime"]=regime;predictions.append(te)
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
        pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
        joblib.dump(dict(scope="exploratory, not deployment",features=FEATURES,models=models),out/"models.joblib")
    report["warning"]="Previously inspected test panels; not independent confirmation. Adding geographic data also changes sample size and training prevalence; not a causal estimate of diversity. Global training sample sparse and geographically uneven. No selecting winners on test or recalibrating on 2020/2023. No globally validated probability, mountain transfer, 90m truth or ecology map."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","trainplan","regionaltest","globaltest","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.trainplan,a.regionaltest,a.globaltest,a.out)
