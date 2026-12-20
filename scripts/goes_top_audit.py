"""Descriptive co-occurrence audit; high cloud top != optical obscuration."""
import argparse,json,pathlib
import numpy as np
import pandas as pd

def stats(d):
    f=d[d.fog==1]
    return dict(n=len(d),fog=len(f),sites=int(d.STATION.nunique()),days=int(d.day.nunique()),
        fog_sites=int(f.STATION.nunique()),fog_days=int(f.day.nunique()),
        fog_fraction=float(d.fog.mean()) if len(d) else None)
def run(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    paths=sorted(pathlib.Path(root).rglob("goes_station_pairs.csv.gz"))
    if len(paths)!=4:raise ValueError("four satellite shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in paths],ignore_index=True);d["slot"]=pd.to_datetime(d.slot,utc=True)
    if d.duplicated(["STATION","slot"]).any():raise ValueError("duplicate station-times")
    d=d[d.height10_seen.eq(True)&d.phase2_seen.eq(True)].copy()
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    d["top_minus_station_m"]=d.height10_value-d.ELEVATION
    # Unknown and clear are distinct. High top is a potential obstruction,
    # not measured optical depth nor evidence of two separate layers.
    p=d.phase2_value;h=d.top_minus_station_m
    d["top_regime"]=np.select([p.eq(0)&h.isna(),p.isin([1,2,3,4])&h.between(0,1000),
        p.isin([1,2,3,4])&(h>2000),p.isin([1,2,3,4])&(h>1000)&(h<=2000)],
        ["retrieved_clear_top","low_cloud_top","high_cloud_top","mid_cloud_top"],"unresolved")
    d["phase_regime"]=np.select([p.eq(0),p.isin([1,2]),p.eq(3),p.eq(4)],["clear","liquid","mixed","ice"],"unknown")
    f=d[d.fog==1];report=dict(status="actual_top_and_ground_fog_cooccurrence_not_opacity_or_calibration",visible_panel=stats(d),
        by_top={k:stats(v) for k,v in d.groupby("top_regime")},by_phase={k:stats(v) for k,v in d.groupby("phase_regime")})
    high=f.top_regime.eq("high_cloud_top")
    observed=f.top_regime.ne("unresolved")
    report["fog_high_top"]={"fog_rows":len(f),"high_top_fog_rows":int(high.sum()),"high_top_fog_sites":int(f.loc[high,"STATION"].nunique()),
        "high_top_fog_days":int(f.loc[high,"day"].nunique()),"resolved_fog_rows":int(observed.sum()),
        "fraction_among_resolved":float(high.sum()/observed.sum()) if observed.sum() else None}
    if "height2_value" in d:
        q=d.dropna(subset=["height10_value","height2_value"]).copy();a=q.height2_value-q.height10_value
        report["paired_height_resolution"]={"rows":len(q),"sites":int(q.STATION.nunique()),"days":int(q.day.nunique()),
            "median_abs_top_difference_m":float(abs(a).median()) if len(q) else None,"p90_abs_top_difference_m":float(abs(a).quantile(.9)) if len(q) else None,
            "high_top_threshold_disagreement":float(((q.height10_value-q.ELEVATION>2000)!=(q.height2_value-q.ELEVATION>2000)).mean()) if len(q) else None}
    report["warning"]="Ground-projected original product grids; no cloud parallax correction. Cloud top retrieval is not cloud base or optical opacity. High cloud plus FG is evidence of co-occurrence, not proof of physically separate layers. Reused 2023 ground panel, no calibrated probability model. No fine-grid atmospheric resolution claim."
    d.to_csv(out/"paired_top_regimes.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
