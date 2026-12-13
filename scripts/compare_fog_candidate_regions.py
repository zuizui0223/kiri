"""Descriptive exact-source/radius comparison of already fitted relative shares.
No independent re-estimation, no transfer test, and no inference from missing species."""
import argparse,json,pathlib
import numpy as np
import pandas as pd

PANEL="50c9509d-22c7-4a22-a47d-8c48425ef4a7|insects"

def read(path,analysis):
    d=pd.read_csv(path,dtype={"sp":str})
    d=d[d.panel_id.eq(PANEL)&d.analysis.eq(analysis)].copy()
    if d.sp.isna().any() or d.sp.duplicated().any():raise ValueError("invalid species keys")
    vals=d[["discovery_log_share_change","validation_log_share_change"]].to_numpy(float)
    if not np.isfinite(vals).all():raise ValueError("nonfinite stored contrasts")
    d["direction"]=np.where((vals>=.1).all(axis=1),1,np.where((vals<=-.1).all(axis=1),-1,0))
    d["candidate"]=d.concordant_exploratory_share_signal.eq(True)
    return d[["sp","species_name","train_sites","test_sites","discovery_log_share_change","validation_log_share_change","direction","candidate"]]

def compare(jp,uk):
    a=jp.merge(uk,on="sp",suffixes=("_jp","_uk"),validate="one_to_one")
    a["both_candidates"]=a.candidate_jp&a.candidate_uk
    a["same_candidate_direction"]=a.both_candidates&a.direction_jp.eq(a.direction_uk)
    a["opposite_candidate_direction"]=a.both_candidates&a.direction_jp.eq(-a.direction_uk)&a.direction_jp.ne(0)
    r=dict(japan_species_rows=len(jp),british_species_rows=len(uk),common_species=len(a),
        both_candidates=int(a.both_candidates.sum()),same_direction=int(a.same_candidate_direction.sum()),
        opposite_direction=int(a.opposite_candidate_direction.sum()),
        opposite_species=a.loc[a.opposite_candidate_direction,"species_name_jp"].tolist())
    return a,r

def run(japan,british,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    j=read(japan,"observer_day_10km")
    results={}
    for a in ("observer_day_10km","primary_observer_day_5km"):
        b=read(british,a);d,r=compare(j,b)
        d.to_csv(out/(a+".csv"),index=False)
        results[a]=r
    report=dict(status="descriptive_comparison_of_stored_regional_contrasts",
        source_runs=[49010232959,49015422983],japan_radius_km=10,results=results,
        warning="Same GBIF dataset and taxon group; the primary comparison also matches catchment radius. Regional species backgrounds, sampled climate ranges, exposure years and protocols can differ. Only the intersection of taxa with stored estimates is compared. Cannot infer cross-region effects for other taxa, a physiological sign reversal, or general transferability.")
    (out/"summary.json").write_text(json.dumps(report,indent=2))
    print("REGIONAL_COMPARISON "+json.dumps(report),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--japan",required=True);p.add_argument("--british",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.japan,a.british,a.out)
