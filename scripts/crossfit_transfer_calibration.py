"""V0.41: cross-fitted calibration of frozen V0.40 regional/global predictions.

Exploratory reuse of 2023 outside-region rows. No weather-model refit.
Primary split excludes both spatial blocks and dates; temporal-only split
is a separate adaptation setting and is not new-station prediction.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from kiri.transfer_calibration import fold_id,logits,offset_fit,fit_slope
from kiri.probability_diagnostics import calibration_diagnostics,reliability
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from scripts.satellite_station_panel import REGION

N=4
MODELS=("regional_hgb","regional_logistic","augmented_hgb","augmented_logistic")
METHODS=("raw","intercept","slope","zone","constant")
KEYS=["STATION","slot"]
def assign_folds(d):
    d=d.copy()
    site=d.groupby("STATION")[["LONGITUDE","LATITUDE"]].median()
    site["spatial_block"]=[f"{int(np.floor((x+180)/2))}:{int(np.floor((y+90)/2))}" for x,y in zip(site.LONGITUDE,site.LATITUDE)]
    site["zone"]=[f"{int(np.floor((x+180)/60))}:{min(5,int(np.floor((y+90)/30)))}" for x,y in zip(site.LONGITUDE,site.LATITUDE)]
    d["spatial_block"]=d.STATION.map(site.spatial_block)
    d["zone"]=d.STATION.map(site.zone)
    d["sitefold"]=d.spatial_block.map(lambda x:fold_id(x,"site",N))
    d["dayfold"]=d.day.map(lambda x:fold_id(x,"day",N))
    if d.groupby("STATION").sitefold.nunique().max()>1:raise ValueError("station split")
    return d

def partitions(d,design):
    if design not in ("new_sites_and_dates","other_dates"):raise ValueError("design")
    for i in range(N):
        for j in range(N):
            te=d[d.sitefold.eq(i)&d.dayfold.eq(j)]
            if not len(te):continue
            tr=d[d.dayfold.ne(j)]
            if design=="new_sites_and_dates":tr=tr[tr.sitefold.ne(i)]
            if set(te.index)&set(tr.index) or set(te.day)&set(tr.day):raise ValueError("time leakage")
            if design=="new_sites_and_dates" and (set(te.STATION)&set(tr.STATION) or set(te.spatial_block)&set(tr.spatial_block)):raise ValueError("space leakage")
            yield i,j,tr,te

def cal_gate(d):
    c=counts(d)
    return c["fog"]>=10 and c["nonfog"]>=10 and c["positive_sites"]>=5 and c["positive_days"]>=5

def crossfit(d,model,design):
    out=[];ledger=[]
    for i,j,tr,te in partitions(d,design):
        row=dict(sitefold=i,dayfold=j,calibration=counts(tr),evaluation_rows=len(te),status="blocked_calibration_support")
        if not cal_gate(tr):ledger.append(row);continue
        z=logits(tr["p_"+model]);y=tr.fog.to_numpy()
        test=logits(te["p_"+model])
        a=offset_fit(z,y);b,c=fit_slope(z,y)
        q=te.copy()
        q["raw"]=te["p_"+model].to_numpy()
        q["intercept"]=expit(a+test)
        q["slope"]=expit(b+c*test)
        q["constant"]=float(y.mean())
        # Fixed geographic partial-pooling candidate: group residual
        # intercepts shrink to zero, learned exclusively from calibration sites/dates.
        local={};support={}
        for key,g in tr.groupby("zone"):
            cc=counts(g);support[key]=cc
            if cc["fog"]>=3 and cc["nonfog"]>=3 and cc["sites"]>=3 and cc["positive_days"]>=3:
                local[key]=offset_fit(b+c*logits(g["p_"+model]),g.fog,penalty=4.)
        q["zone_offset"]=q.zone.map(local).fillna(0.)
        q["zone_supported"]=q.zone.isin(local)
        q["zone"]=expit(b+c*test+q.zone_offset.to_numpy())
        q["fold_key"]=f"{i}:{j}"
        out.append(q)
        row.update(status="evaluated",intercept_only=a,intercept=b,slope=c,calibration_prevalence=float(y.mean()),
                   supported_zones=len(local),zone_supported_test_rows=int(q.zone_supported.sum()),
                   zone_coefficients=local,zone_calibration_support=support)
        ledger.append(row)
    return (pd.concat(out,ignore_index=True) if out else d.iloc[:0].copy()),ledger

def within_fold_auc(d,method):
    # Fold-specific intercept/slope can change pooled ordering across folds.
    # Use only comparable positives/negatives within each same held-out fold.
    wins=0.;pairs=0
    for _,g in d.groupby("fold_key"):
        n=int(g.fog.sum());m=len(g)-n
        if n and m:
            w=n*m
            wins+=float(roc_auc_score(g.fog,g[method]))*w;pairs+=w
    return dict(auc=float(wins/pairs) if pairs else None,positive_negative_pairs=pairs)

def equal_station_brier(d,method):
    a=d.assign(error=(d[method]-d.fog)**2)
    return float(a.groupby("STATION").error.mean().mean())

def summarize(q,parent,prev):
    result=dict(status="blocked_evaluation_support",parent=counts(parent),supported=counts(q),
                coverage=len(q)/len(parent) if len(parent) else None)
    if not len(q) or len(q)<.8*len(parent) or not enough(q,30):return result
    result.update(status="evaluated_crossfit",zone_supported_fraction=float(q.zone_supported.mean()),methods={},paired={})
    for name in METHODS:
        m=metrics(q.fog,q[name],prev)
        baseline=float(np.mean((q.fog-q.constant)**2))
        m["skill_against_fold_calibration_constant"]=float(1-m["brier"]/baseline) if baseline>0 else None
        result["methods"][name]=dict(metrics=m,calibration=calibration_diagnostics(q.fog,q[name]),
           within_fold_auc=within_fold_auc(q,name),equal_station_brier=equal_station_brier(q,name))
    for a,b in [("raw","intercept"),("intercept","slope"),("slope","zone"),("raw","slope"),("raw","zone"),("constant","slope"),("constant","zone")]:
        result["paired"][a+"__"+b]={k:paired_delta(q,a,b,k) for k in ("day","STATION","spatial_block")}
    return result

def run(root,out):
    root=pathlib.Path(root);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=json.loads((root/"summary.json").read_text())
    if parent["status"]!="exploratory_geographic_augmentation_complexity_factorial":raise ValueError("wrong pinned parent")
    d=pd.read_csv(root/"predictions.csv.gz",dtype={"STATION":str})
    d=d[d.diagnostic_panel.eq("outside_region_2023")].copy().reset_index(drop=True)
    d["slot"]=pd.to_datetime(d.slot,utc=True,errors="raise")
    if len(d)!=14922 or d.duplicated(KEYS).any() or not d.slot.dt.year.eq(2023).all() or not d.fog.isin([0,1]).all():raise ValueError("wrong pinned panel")
    w,e,s,n=REGION
    if (d.LONGITUDE.between(w,e)&d.LATITUDE.between(s,n)).any():raise ValueError("regional rows in outside panel")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d=assign_folds(d)
    report=dict(status="exploratory_crossfit_calibration_transfer",source_run=49012734327,rows=len(d),regimes={})
    predictions=[];bins=[]
    for regime in ("day","night","twilight"):
        a=d[d.diagnostic_regime.eq(regime)].copy()
        rr=parent["regimes"][regime]
        prev=float(rr["reference_train_prevalence"])
        available=[m for m in MODELS if m in rr["panels"]["outside_region_2023"]["groups"]["all"]["models"]]
        result={}
        report["regimes"][regime]=result
        for m in available:
            result[m]={}
            if not a["p_"+m].between(0,1).all():raise ValueError("invalid saved score")
            for design in ("new_sites_and_dates","other_dates"):
                q,ledger=crossfit(a,m,design)
                summary=summarize(q,a,prev)
                summary["folds"]=ledger
                result[m][design]=summary
                if len(q):
                    q["base_model"]=m;q["calibration_design"]=design
                    fields=KEYS+["fog","diagnostic_regime","base_model","calibration_design","fold_key","sitefold","dayfold","spatial_block","zone_supported"]+list(METHODS)
                    predictions.append(q[fields])
                    if summary["status"]=="evaluated_crossfit":
                        for method in METHODS:
                            for z in reliability(q.fog,q[method]):bins.append(dict(regime=regime,model=m,design=design,method=method,**z))
    if predictions:
        pd.concat(predictions,ignore_index=True).to_csv(out/"crossfit_predictions.csv.gz",index=False)
    if bins:pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)
    report["warning"]="2023 previously inspected; cross-fitted recalibration is exploratory adaptation, not fresh confirmation or zero-label geographic transfer. Both fold dimensions are independent of weather outcomes; other_dates permits known stations and uses dates on both sides of target, not prospective forecasting. Zone offsets may fall back to zero. Bootstrap intervals conditional on fixed out-of-fold predictions, separate cluster sensitivities, not full recalibration uncertainty. No global field release, no ecology or annual fog-hour inference."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    # Compact log, full fold and cluster records retained in artifact.
    compact={r:{m:{k:{**{z:v[z] for z in ("status","coverage","supported")},"methods":{n:{"bss":u["metrics"]["brier_skill"],"auc":u["metrics"].get("roc_auc"),"within_fold_auc":u["within_fold_auc"]["auc"],"skill_vs_cal_constant":u["metrics"]["skill_against_fold_calibration_constant"],"mean_p":u["metrics"]["mean_probability"],"obs":u["metrics"]["prevalence"],"slope":u["calibration"]["slope"]} for n,u in v.get("methods",{}).items()},"paired":v.get("paired",{})} for k,v in designs.items()} for m,designs in ms.items()} for r,ms in report["regimes"].items()}
    print(json.dumps(dict(status=report["status"],rows=len(d),regimes=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
