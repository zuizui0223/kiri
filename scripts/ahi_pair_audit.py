"""Audit actual V0.11 AHI/ERA5 pairs without training on seven positives."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
def run(inp,out):
    inp=pathlib.Path(inp);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    def read(name):
        p=list(inp.rglob(name))
        if len(p)!=1:raise ValueError(f"missing or duplicate {name}")
        return pd.read_csv(p[0])
    s=read("station_pairs.csv.gz");c=read("model_column_pairs.csv.gz")
    r=read("per_scene_rank_correlations.csv")
    def desc(v):
        v=pd.to_numeric(v,errors="coerce").dropna()
        return dict(n=len(v),median=float(v.median()) if len(v) else None,
                    q25=float(v.quantile(.25)) if len(v) else None,q75=float(v.quantile(.75)) if len(v) else None,
                    positive=int((v>0).sum()),negative=int((v<0).sum()))
    groups={}
    for regime,g in s.groupby("regime"):
        q=g[g.fog.isin([0,1])]
        groups[str(regime)]=dict(rows=len(g),labelled=len(q),fog=int((q.fog==1).sum()),
            fog_days=int(q.loc[q.fog==1,"slot"].nunique()),positive_sites=int(q.loc[q.fog==1,"station"].nunique()),
            support={k:float(pd.to_numeric(q[k],errors="coerce").notna().mean()) if len(q) else None
                for k in ["bt104_K","btd_104_39_K","btd_104_124_K","lwc_at_station_height_g_m3","model_cloud_fraction_at_station_height"]})
    corr={f"{g}|{f}":desc(v.rho) for (g,f),v in r.groupby(["regime","feature"])}
    report=dict(status="descriptive_satellite_model_agreement_not_observed_fog_skill",
        station_rows=len(s),model_column_rows=len(c),station_support=groups,scene_rank_correlations=corr,
        calibration_status="blocked_fewer_than_30_fog_labels_and_insufficient_independent_events",
        note="Day/night separate; AHI spectral signal and model liquid association cannot establish fog, phase or observed upper-cloud opacity. No pixel-level significance test.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.input,a.out)
