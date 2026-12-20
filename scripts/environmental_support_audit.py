"""V0.44: can label-blind environmental support flag geographic failure?
Use only 2024 features to define support, and already-inspected frozen scores
to audit it. No weather-model refit; no threshold chosen from test outcomes.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from kiri.environmental_support import FEATURES,fit_scaler,embed,block_distances,thresholds
from kiri.transfer_decomposition import brier_parts,auc_parts
from scripts.weather_only_transfer import load,REQ
from scripts.geographic_augmentation import combine
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
KEYS=["STATION","slot"]
MODELS=("regional_hgb","regional_logistic","augmented_hgb","augmented_logistic")

def station_blocks(d):
    d=d.copy()
    p=d.groupby("STATION")[["LONGITUDE","LATITUDE"]].median()
    p["support_block"]=[f"{int(np.floor((x+180)/2))}:{int(np.floor((y+90)/2))}" for x,y in zip(p.LONGITUDE,p.LATITUDE)]
    d["support_block"]=d.STATION.map(p.support_block)
    return d

def rho(a,b):
    r=spearmanr(a,b).statistic if len(a)>2 and pd.Series(a).nunique()>1 and pd.Series(b).nunique()>1 else np.nan
    return float(r) if np.isfinite(r) else None

def stat(d,p,ref):
    r={"counts":counts(d),"passes_label_gate":enough(d,30)}
    if len(d):
        r.update(metrics=metrics(d.fog,d[p],ref),station_brier=brier_parts(d,p,"STATION")[0],
                 within_station_ranking=auc_parts(d,p,"STATION"))
    return r

def assess(q,p,prev,cut):
    q=q.copy();q["reference"]=prev
    q["excess"]=(q[p]-q.fog)**2-(prev-q.fog)**2
    q["positive_loss"]=q.excess.clip(lower=0.)
    keep=q.distance.le(cut)
    q["supported"]=keep
    q["fallback"]=np.where(keep,q[p],prev)
    # Keep excluded observations in the denominator; fallback is an explicit
    # diagnostic policy, not evidence that excluded locations are fog-free.
    n=len(q);fg=int(q.fog.sum());loss=float(q.positive_loss.sum())
    s=q.groupby("STATION").agg(n=("fog","size"),fog=("fog","sum"),
             median_distance=("distance","median"),flag_fraction=("supported",lambda x:1.-x.mean()),
             average_excess=("excess","mean"),total_excess=("excess","sum"),
             predicted=(p,"mean"),observed=("fog","mean"),
             elevation=("ELEVATION","median"),height_offset=("era5_lowest_height_offset_m","median"))
    pos=s.total_excess.clip(lower=0.)
    flagged_station=s.flag_fraction.ge(.5)
    total=float(pos.sum())
    result=dict(coverage=float(keep.mean()),positive_coverage=float(q.loc[keep,"fog"].sum()/fg) if fg else None,
        rejected_share_of_positive_row_loss=float(q.loc[~keep,"positive_loss"].sum()/loss) if loss else None,
        median_distance_vs_station_excess_rho=rho(s.median_distance,s.average_excess),
        station_flag_fraction_vs_station_excess_rho=rho(s.flag_fraction,s.average_excess),
        elevation_vs_station_excess_rho=rho(s.elevation,s.average_excess),
        height_offset_vs_station_excess_rho=rho(s.height_offset,s.average_excess),
        majority_flagged_station_share_positive_excess=float(pos[flagged_station].sum()/total) if total else None,
        stations_majority_flagged=int(flagged_station.sum()),
        groups={"all":stat(q,p,prev),"supported":stat(q[keep],p,prev),"rejected":stat(q[~keep],p,prev),
                "all_with_constant_fallback":stat(q,"fallback",prev)},
        fallback_gain={g:paired_delta(q,p,"fallback",g) for g in ("day","STATION","support_block")})
    return result,s.reset_index()

def run(regional,globaltrain,plan,parent,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);parent=pathlib.Path(parent)
    summary=json.loads((parent/"summary.json").read_text())
    if summary["status"]!="exploratory_geographic_augmentation_complexity_factorial":raise ValueError("wrong frozen parent")
    a,g=load(regional,2024),load(globaltrain,2024)
    plan=json.loads(pathlib.Path(plan).read_text())
    if plan["year"]!=2024:raise ValueError("wrong fit plan")
    forbidden={str(x["id"]) for x in plan["sites"]}
    if not set(a.STATION)<=forbidden:raise ValueError("unknown fit station")
    g=g[~g.STATION.isin(forbidden)].copy()
    a,g,combined,changed=combine(a,g)
    # Assign consistent blocks using both train/cal metadata, never labels.
    combined=station_blocks(combined)
    a=combined[combined.training_source.eq("regional")].copy()
    d=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    if d.duplicated(KEYS).any() or not d.fog.isin([0,1]).all() or set(d.STATION)&(set(combined.STATION)|forbidden):
        raise ValueError("wrong test keys/fit site overlap")
    if len(d)!=49877 or not d[d.diagnostic_panel.eq("outside_region_2023")].slot.dt.year.eq(2023).all() or not d[d.diagnostic_panel.eq("regional_2020")].slot.dt.year.eq(2020).all():raise ValueError("unexpected frozen test panel")
    d=station_blocks(d)
    report=dict(status="exploratory_training_only_environmental_support_audit",source_run=49012734327,
        training_sources={"regional":len(a),"augmented":len(combined)},changed_date_roles=changed,regimes={})
    distances=[];stations=[]
    for regime in ("day","night","twilight"):
        rr=summary["regimes"][regime];models=rr["panels"]["outside_region_2023"]["groups"]["all"]["models"]
        prev=float(rr["reference_train_prevalence"])
        report["regimes"][regime]={}
        q=d[d.diagnostic_regime.eq(regime)].copy()
        for scope,source in [("regional",a),("augmented",combined)]:
            names=[n for n in MODELS if n.startswith(scope+"_") and n in models]
            if not names:continue
            train=source[source.nominal_illumination.eq(regime)&source.split.eq("train")].dropna(subset=REQ)
            cal=source[source.nominal_illumination.eq(regime)&source.split.eq("cal")].dropna(subset=REQ)
            params=fit_scaler(train)
            x=embed(train,params)
            dc=block_distances(x,train.support_block,embed(cal,params),cal.support_block)
            cuts=thresholds(dc)
            qq=q.copy();qq["distance"]=block_distances(x,train.support_block,embed(qq,params),qq.support_block)
            rec=dict(train_rows=len(train),calibration_rows=len(cal),training_blocks=int(train.support_block.nunique()),
                scaler=params,thresholds=cuts,panels={})
            report["regimes"][regime][scope]=rec
            distances.append(qq[KEYS+["fog","diagnostic_panel","diagnostic_regime","support_block","distance"]].assign(scope=scope))
            for panel,z in qq.groupby("diagnostic_panel"):
                rec["panels"][panel]={"distance_median":float(z.distance.median()),"distance_q95":float(z.distance.quantile(.95)),"models":{}}
                for model in names:
                    col="p_"+model
                    if not z[col].between(0,1).all():raise ValueError("invalid frozen probabilities")
                    m={}
                    for key,cut in cuts.items():
                        result,ss=assess(z,col,prev,cut)
                        m[key]=result
                        if key=="q95":stations.append(ss.assign(regime=regime,scope=scope,panel=panel,model=model))
                    rec["panels"][panel]["models"][model]=m
    if distances:pd.concat(distances,ignore_index=True).to_csv(out/"row_support.csv.gz",index=False)
    if stations:pd.concat(stations,ignore_index=True).to_csv(out/"station_support_q95.csv.gz",index=False)
    report["warning"]="Support thresholds derived from 2024 calibration covariates only, not outcomes or external errors. Distance is a fixed exploratory proxy, not a calibrated uncertainty or guaranteed domain boundary. Same geographic blocks excluded, but training sites not necessarily geographically representative. Selection changes evaluation population; always report coverage and positive coverage, compare constant on same rows. Constant fallback illustrative, not operational forecast. Previously inspected test panels; no fresh confirmation, annual exposure or ecology-map certification."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={}
    for regime,scopes in report["regimes"].items():
        compact[regime]={}
        for scope,v in scopes.items():
            compact[regime][scope]={"cuts":v["thresholds"],"panels":{}}
            for panel,p in v["panels"].items():
                compact[regime][scope]["panels"][panel]={}
                for m,cs in p["models"].items():
                    z=cs["q95"];groups=z["groups"]
                    compact[regime][scope]["panels"][panel][m]={k:z[k] for k in ("coverage","positive_coverage","rejected_share_of_positive_row_loss","median_distance_vs_station_excess_rho","elevation_vs_station_excess_rho","height_offset_vs_station_excess_rho","majority_flagged_station_share_positive_excess","stations_majority_flagged")}
                    compact[regime][scope]["panels"][panel][m]["groups"]={k:{"counts":u["counts"],"bss":u.get("metrics",{}).get("brier_skill"),"auc":u.get("metrics",{}).get("roc_auc")} for k,u in groups.items()}
    print(json.dumps(dict(status=report["status"],regimes=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","plan","parent","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.plan,a.parent,a.out)
