"""V0.43: split transferable ranking/accuracy into spatial and temporal components.

Reuse frozen predictions only. No calibration or ranking refit, no new
independent outcomes. Station means describe sampled slots, not annual exposure.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.transfer_decomposition import auc_parts,brier_parts,loss_concentration
from scripts.external_profile_benchmark import counts
KEYS=["STATION","slot"]
MODELS=("regional_hgb","regional_logistic","augmented_hgb","augmented_logistic")
def summarize(d,method,ref):
    a,site=brier_parts(d,method,"STATION");b,day=brier_parts(d,method,"slot")
    r=dict(counts=counts(d),station_ranking=auc_parts(d,method,"STATION"),
        simultaneous_ranking=auc_parts(d,method,"slot"),station_brier=a,slot_brier=b,
        loss_concentration=loss_concentration(d,method,ref))
    return r,site

def run(parent,cal,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);cal=pathlib.Path(cal)
    j=json.loads((parent/"summary.json").read_text());k=json.loads((cal/"summary.json").read_text())
    if j["status"]!="exploratory_geographic_augmentation_complexity_factorial" or k["status"]!="exploratory_crossfit_calibration_transfer":raise ValueError("wrong pinned source")
    d=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    c=pd.read_csv(cal/"crossfit_predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    for q in (d,c):
        q["slot"]=pd.to_datetime(q.slot,utc=True,errors="raise")
        q["day"]=q.slot.dt.strftime("%Y-%m-%d")
        if not q.fog.isin([0,1]).all():raise ValueError("invalid labels")
    if d.duplicated(KEYS).any() or c.duplicated(KEYS+["base_model","calibration_design"]).any():raise ValueError("duplicate keys")
    if len(d[d.diagnostic_panel.eq("outside_region_2023")])!=14922:raise ValueError("wrong outside panel")
    ref=d[KEYS+["fog","diagnostic_regime","diagnostic_panel"]]
    z=c.merge(ref,on=KEYS,how="left",validate="many_to_one",suffixes=("","_source"))
    if not z.fog.eq(z.fog_source).all() or not z.diagnostic_regime.eq(z.diagnostic_regime_source).all() or not z.diagnostic_panel.eq("outside_region_2023").all():raise ValueError("crossfit parent mismatch")
    report=dict(status="descriptive_spatiotemporal_transfer_decomposition",sources=[49012734327,49016891962],
                raw={},crossfit={})
    stations=[]
    for (panel,regime),q in d.groupby(["diagnostic_panel","diagnostic_regime"]):
        q=q.copy()
        q["reference"]=float(j["regimes"][regime]["reference_train_prevalence"])
        rec={}
        for model in MODELS:
            col="p_"+model
            if col not in q or q[col].isna().all():continue
            if not q[col].between(0,1).all():raise ValueError("noncomplete base predictions")
            r,s=summarize(q,col,"reference");rec[model]=r
            stations.append(s.assign(panel=panel,regime=regime,model=model,method="raw",design="none"))
        report["raw"].setdefault(panel,{})[regime]=rec
    for (regime,model,design),q in c.groupby(["diagnostic_regime","base_model","calibration_design"]):
        rr=k["regimes"][regime][model][design]
        if rr["status"]!="evaluated_crossfit":continue
        a=d[d.diagnostic_panel.eq("outside_region_2023")&d.diagnostic_regime.eq(regime)]
        chk=q.merge(a[KEYS+["p_"+model]],on=KEYS,validate="one_to_one")
        if len(chk)!=len(q) or not np.allclose(chk.raw,chk["p_"+model],rtol=0,atol=1e-10):raise ValueError("frozen raw replay mismatch")
        rec={}
        for method in ("raw","intercept","slope","zone","constant"):
            r,s=summarize(q,method,"constant");rec[method]=r
            stations.append(s.assign(panel="outside_region_2023",regime=regime,model=model,method=method,design=design))
        # Algebraic comparison to exactly the same fold-specific constant.
        b=rec["constant"]["station_brier"]
        for method,r in rec.items():
            v=r["station_brier"]
            r["brier_improvement_vs_constant_parts"]={
               "total":b["brier"]-v["brier"],
               "station_mean_bias":b["group_mean_bias_squared"]-v["group_mean_bias_squared"],
               "within_station_centered":b["centered_error"]-v["centered_error"]}
        report["crossfit"].setdefault(regime,{}).setdefault(model,{})[design]=rec
    if stations:pd.concat(stations,ignore_index=True).to_csv(out/"station_sampled_means.csv.gz",index=False)
    report["warning"]="Descriptive decomposition on reused panels. Group-mean bias squared includes sampling noise and systematic miscalibration; centered error is not pure meteorological variance. Same-slot ranking is not same atmospheric column or true subpixel skill. Within-site AUC only mixed-label sites; pair-weighted and equal-group estimates differ. Brier parts by station and by time are separate identities, not additive to each other. Group means on observed dates/known labels only, not annual climatology or land-area exposure. No new fit, no candidate ranking release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    def compact(r):
        return dict(within_site_auc=r["station_ranking"]["within_auc"],between_site_auc=r["station_ranking"]["between_auc"],
          mixed_sites=r["station_ranking"]["mixed_groups"],same_slot_auc=r["simultaneous_ranking"]["within_auc"],
          site_mean_rho=r["station_brier"]["group_mean_rank_rho"],station_bias2=r["station_brier"]["group_mean_bias_squared"],
          centered=r["station_brier"]["centered_error"],loss=r["loss_concentration"],
          delta=r.get("brier_improvement_vs_constant_parts"))
    print(json.dumps(dict(status=report["status"],raw={p:{r:{m:compact(v) for m,v in models.items()} for r,models in regs.items()} for p,regs in report["raw"].items()},
       crossfit_night_primary={m:{n:compact(v) for n,v in ds.get("new_sites_and_dates",{}).items()} for m,ds in report["crossfit"].get("night",{}).items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",required=True);p.add_argument("--cal",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.parent,a.cal,a.out)
