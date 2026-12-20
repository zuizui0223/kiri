"""V0.50: frozen environmental support failures in mountain fog.
Explain exact third-block witness distance using its additive squared components.
No change to original cutoff, model, labels or predictions. Not feature causality.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts.weather_only_transfer import load,REQ
from scripts.geographic_augmentation import combine
from scripts.environmental_support_audit import station_blocks
from scripts.external_profile_benchmark import counts
from kiri.environmental_support import GROUPS,fit_scaler,embed,thresholds,block_distances
from kiri.support_replay import check_scaler
from kiri.support_components import third_block_witness,components
KEYS=["STATION","slot"]
COMP=[g+"_"+v for g in GROUPS for v in ("value","missing")]
def read(p):
    q=pd.read_csv(p,dtype={"STATION":str},low_memory=False)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    return q
def describe(q,cut):
    r=dict(counts=counts(q))
    if not len(q):return r
    r.update(coverage=float(q.distance.le(cut).mean()),median_distance=float(q.distance.median()))
    z=q[q.distance.gt(cut)].copy()
    r["rejected"]=counts(z)
    if not len(z):return r
    # Each row's components sum to its witness distance squared. Normalize
    # within row; then average within station, then across stations.
    v=z[COMP].div(z.distance**2,axis=0)
    if not np.allclose(v.sum(axis=1),1,atol=1e-9):raise ValueError("component normalization")
    v["STATION"]=z.STATION
    mean=v.groupby("STATION")[COMP].mean().mean()
    r["equal_station_component_shares"]={k:float(mean[k]) for k in COMP}
    r["equal_station_family_shares"]={g:float(mean[g+"_value"]+mean[g+"_missing"]) for g in GROUPS}
    r["equal_station_missing_share"]=float(sum(mean[g+"_missing"] for g in GROUPS))
    fam=pd.DataFrame({g:z[g+"_value"]+z[g+"_missing"] for g in GROUPS})
    r["dominant_family_counts"]={k:int(v) for k,v in fam.idxmax(axis=1).value_counts().items()}
    r["geometry"]={k:float(z[k].median()) if z[k].notna().any() else None for k in
        ("ELEVATION","era5_lowest_height_offset_m","surface_depression_K","era5_lowest_rh_water")}
    r["missing_feature_fractions"]={k:float(z[k].isna().mean()) for fs in GROUPS.values() for k in fs}
    return r
def run(regional,globaltrain,plan,support,mountain,prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    a,g=load(regional,2024),load(globaltrain,2024)
    forbidden={str(v["id"]) for v in json.loads(pathlib.Path(plan).read_text())["sites"]}
    _,_,both,_=combine(a,g[~g.STATION.isin(forbidden)].copy());both=station_blocks(both)
    ref=json.loads((pathlib.Path(support)/"summary.json").read_text())
    d=station_blocks(load(pathlib.Path(mountain)/"surface_route_pairs.csv.gz",2019))
    if len(d)!=34935:raise ValueError("wrong mountain panel")
    old=station_blocks(read(pathlib.Path(prior)/"predictions.csv.gz"))
    old=old[old.diagnostic_panel.eq("outside_region_2023")&old.diagnostic_regime.eq("night")].copy()
    olddist=read(pathlib.Path(support)/"row_support.csv.gz")
    # Frozen predictions from V0.49 are a replay reference, not used to fit.
    pred=read(pathlib.Path(mountain).parent/"mountain_eval"/"predictions.csv.gz")
    if pred.duplicated(KEYS+["scope"]).any():raise ValueError("duplicate archived distance")
    d=d[d.nominal_illumination.eq("night")].dropna(subset=REQ).copy()
    if len(d)!=13864 or int(d.fog.sum())!=200:raise ValueError("wrong mountain night panel")
    report=dict(status="frozen_mountain_novelty_component_audit",source_runs=[49044272015,49040704549,49012734327],models={})
    rows=[]
    for scope,src in [("regional",both[both.training_source.eq("regional")]),("augmented",both)]:
        spec=ref["regimes"]["night"][scope];tr=src[src.nominal_illumination.eq("night")&src.split.eq("train")].dropna(subset=REQ)
        ca=src[src.nominal_illumination.eq("night")&src.split.eq("cal")].dropna(subset=REQ)
        if len(tr)!=spec["train_rows"] or len(ca)!=spec["calibration_rows"]:raise ValueError("training counts changed")
        params=spec["scaler"];check_scaler(fit_scaler(tr),params)
        x=embed(tr,params);cuts=thresholds(block_distances(x,tr.support_block,embed(ca,params),ca.support_block))
        if not all(np.isclose(cuts[k],spec["thresholds"][k],rtol=1e-9,atol=1e-10) for k in cuts):raise ValueError("threshold replay")
        cut=spec["thresholds"]["q95"];rec={"q95":cut,"panels":{}}
        report["models"][scope]=rec
        for panel,q,v in [("mountain2019",d,pred[pred.scope.eq(scope)&pred.regime.eq("night")]),("outside2023",old,olddist[olddist.scope.eq(scope)&olddist.diagnostic_panel.eq("outside_region_2023")&olddist.diagnostic_regime.eq("night")])]:
            q=q.copy()
            y=embed(q,params)
            dist,ix=third_block_witness(x,tr.support_block,y,q.support_block)
            match=q[KEYS].merge(v[KEYS+["distance","fog"]],on=KEYS,how="left",validate="one_to_one")
            if not np.allclose(dist,match.distance,atol=1e-10,rtol=1e-8) or not q.fog.reset_index(drop=True).eq(match.fog).all():raise ValueError("archived distance/label replay")
            q["distance"]=dist;q["witness_station"]=tr.STATION.to_numpy()[ix];q["witness_block"]=tr.support_block.to_numpy()[ix]
            if q.witness_block.eq(q.support_block).any():raise ValueError("same block witness")
            for k,u in components(x,y,ix).items():q[k]=u
            if not np.allclose(q[COMP].sum(axis=1),dist**2,rtol=1e-9,atol=1e-12):raise ValueError("component distance identity")
            q["elev_band"]=np.select([q.ELEVATION.ge(1500),q.ELEVATION.ge(500)],["high1500","mid500"],"low")
            rec["panels"][panel]={}
            for elev,z in [("all",q),*list(q.groupby("elev_band"))]:
                rec["panels"][panel][elev]={k:describe(v,cut) for k,v in [("all",z),("fog",z[z.fog.eq(1)]),("nonfog",z[z.fog.eq(0)])]}
            rows.append(q[KEYS+["fog","ELEVATION","elev_band","distance","witness_station","witness_block"]+COMP].assign(scope=scope,panel=panel))
    pd.concat(rows,ignore_index=True).to_csv(out/"witness_components.csv.gz",index=False)
    report["warning"]="Exploratory reuse of evaluated 2019/2023 panels. Third nearest distinct block witness, not causal feature attribution; ties may have different components. Squared distance contributions are exact for selected witness, not unique explanations of gate rejection. Missingness indicators and imputed-value discrepancies are separate. No changed gate, removal of features, recalibration, or mountain probability release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    # Compact log, retain all groups in artifact.
    compact={s:{p:{e:{k:{a:z.get(a) for a in ("counts","coverage","median_distance","rejected","equal_station_family_shares","equal_station_missing_share","dominant_family_counts","geometry")} for k,z in g.items()} for e,g in v.items()} for p,v in r["panels"].items()} for s,r in report["models"].items()}
    print(json.dumps(dict(status=report["status"],models=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("regional","globaltrain","plan","support","mountain","prior","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.regional,a.globaltrain,a.plan,a.support,a.mountain,a.prior,a.out)
