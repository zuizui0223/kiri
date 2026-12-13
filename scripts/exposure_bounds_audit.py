"""V0.46: preserve unresolved exposure rather than treating it as clear skies.

Reuses known-label 2020/2023 V0.40+V0.44 rows; separately reconstructs all
planned 2020 night slots, including missing labels/model inputs. No new fitting.
Optional fresh 2019 artifacts may be audited using the same exact accounting.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.exposure_bounds import summarize_stations,summarize
from scripts.satellite_subgrid_audit import solar_regime
KEYS=["STATION","slot"]

def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def fixed_frame(root,year):
    root=pathlib.Path(root);plan=json.loads((root/"plan.json").read_text())
    if plan["year"]!=year:raise ValueError("wrong plan year")
    sites=pd.DataFrame(plan["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE"})
    if sites.STATION.duplicated().any():raise ValueError("duplicate plan station")
    slots=pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True))
    if len(slots)!=192 or slots.has_duplicates or not (slots.year==year).all():raise ValueError("wrong calendar")
    q=sites[["STATION","LONGITUDE","LATITUDE"]].merge(pd.DataFrame({"slot":slots}),how="cross")
    q["planned_regime"]=solar_regime(q)
    d=read(root/"scheduled.csv.gz")
    if d.duplicated(KEYS).any() or not d.slot.isin(slots).all() or set(d.STATION)-set(sites.STATION):raise ValueError("invalid scheduled reports")
    if not d.fog.dropna().isin([0,1]).all():raise ValueError("nonbinary report")
    d=d[KEYS+["fog","illumination"]].rename(columns={"illumination":"report_regime"})
    q=q.merge(d,on=KEYS,how="left",validate="one_to_one")
    q["label_known_matching_regime"]=q.report_regime.eq(q.planned_regime)
    # Regime boundaries use planned geometry for the denominator. Mismatch is
    # unresolved for this nominal-night target rather than reassigned post hoc.
    q["fog"]=q.fog.where(q.label_known_matching_regime)
    return q[q.planned_regime.eq("night")].copy()

def align_supported(q,scope,cut,p):
    if q.duplicated(KEYS).any() or not q[p].between(0,1).all() or not np.isfinite(q.distance).all():raise ValueError("invalid matched score")
    a=q[KEYS+["fog","distance",p]].rename(columns={p:"p"}).copy()
    a["supported"]=a.distance.le(cut)
    return a

def complete_calendar(frame,score):
    q=frame.merge(score[KEYS+["fog","p","supported"]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_source"))
    valid=q.fog.notna()&q.fog_source.notna()
    if not q.loc[valid,"fog"].eq(q.loc[valid,"fog_source"]).all():raise ValueError("calendar label mismatch")
    q["p"]=q.p.where(q.fog.notna()&q.fog_source.notna())
    q["supported"]=q.supported.eq(True)&q.p.notna()
    return q

def add_result(report,tables,frame,panel,denominator,model):
    s=summarize_stations(frame)
    report["panels"].setdefault(panel,{}).setdefault(denominator,{})[model]=summarize(s)
    tables.append(s.assign(panel=panel,denominator=denominator,model=model))

def run(parent,support,calendar,out,fresh_panel=None,fresh_predictions=None):
    parent=pathlib.Path(parent);support=pathlib.Path(support);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    j=json.loads((support/"summary.json").read_text())
    if j["status"]!="exploratory_training_only_environmental_support_audit":raise ValueError("wrong support artifact")
    d=read(parent/"predictions.csv.gz");r=read(support/"row_support.csv.gz")
    d=d[d.diagnostic_regime.eq("night")].copy();r=r[r.diagnostic_regime.eq("night")].copy()
    if d.duplicated(KEYS).any() or r.duplicated(KEYS+["scope"]).any() or len(d)!=21011:raise ValueError("wrong parent night rows")
    if len(d[d.diagnostic_panel.eq("regional_2020")])!=14823 or len(d[d.diagnostic_panel.eq("outside_region_2023")])!=6188:raise ValueError("wrong panels")
    frame=fixed_frame(calendar,2020)
    report=dict(status="sampled_exposure_bounds_and_rank_identification_not_climatology",source_runs=[49012734327,49040704549,48979462267],panels={})
    tables=[]
    for scope in ("regional","augmented"):
        m=scope+"_hgb"
        cut=float(j["regimes"]["night"][scope]["thresholds"]["q95"])
        v=r[r.scope.eq(scope)][KEYS+["fog","distance","diagnostic_panel"]]
        q=d.merge(v,on=KEYS,how="left",validate="one_to_one",suffixes=("","_support"))
        if not q.fog.eq(q.fog_support).all() or not q.diagnostic_panel.eq(q.diagnostic_panel_support).all():raise ValueError("support row identity")
        for panel,g in q.groupby("diagnostic_panel"):
            score=align_supported(g,scope,cut,"p_"+m)
            add_result(report,tables,score,panel,"known_label_slots",m)
            if panel=="regional_2020":
                full=complete_calendar(frame,score)
                add_result(report,tables,full,panel,"all_planned_nominal_night_slots",m)
    if bool(fresh_panel)!=bool(fresh_predictions):raise ValueError("fresh panel and predictions must be supplied together")
    if fresh_panel:
        f=fixed_frame(fresh_panel,2019)
        v=read(pathlib.Path(fresh_predictions)/"predictions.csv.gz")
        for scope in ("regional","augmented"):
            m=scope+"_hgb";q=v[v.scope.eq(scope)&v.diagnostic_regime.eq("night")].copy()
            if not len(q):continue
            cut=float(j["regimes"]["night"][scope]["thresholds"]["q95"])
            score=align_supported(q,scope,cut,"p_"+m)
            add_result(report,tables,score,"outside_region_2019","matched_label_slots",m)
            add_result(report,tables,complete_calendar(f,score),"outside_region_2019","all_planned_nominal_night_slots",m)
    pd.concat(tables,ignore_index=True).to_csv(out/"station_exposure_bounds.csv.gz",index=False)
    report["warning"]="Score bounds condition on supplied supported p being fixed and allow unsupported/unavailable p anywhere in [0,1]. They are not confidence intervals for true fog occurrence; supported predictions still have calibration and model error. Observation bounds treat missing labels as unknown binary values. Known-label panel is not the planned schedule; all-planned 2020/optional 2019 includes unavailable reports and prediction rows. The weather predictions were only acquired on labelled rows, so full-frame score bounds include this design missingness. Equal sampled slots are not contiguous intervals or annual fog hours. Pair counts not independent; no inferential p-values. No ecological covariate release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","support","calendar","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--fresh-panel");p.add_argument("--fresh-predictions")
    a=p.parse_args();run(a.parent,a.support,a.calendar,a.out,a.fresh_panel,a.fresh_predictions)
