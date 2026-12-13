"""Compare modeled grid-mean LWC and cloud-normalized proxy to retrieved positive LWC.
This is a descriptive amount diagnostic, not direct point truth or calibration."""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
def run(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=sorted(pathlib.Path(root).rglob("lwc_pairs.csv.gz"))
    report=dict(status="blocked_no_exact_lwc_pairs",available_shards=len(p),cases={})
    if p:
        d=pd.concat([pd.read_csv(x) for x in p],ignore_index=True)
        if d.duplicated(["site","slot","requested_agl_m","case"]).any():raise ValueError("duplicate amount pairs")
        # Common support for both quantities; no division at tiny cloud cover.
        d["cloud_normalized_proxy_g_m3"]=np.where(d.model_cloud_fraction>=.05,d.model_gridmean_lwc_g_m3/d.model_cloud_fraction.clip(lower=.05),np.nan)
        for case,g in d.groupby("case"):
            r=dict(rows=len(g),sites=int(g.site.nunique()),days=int(g.day.nunique()),groups={});report["cases"][case]=r
            for name,q0 in [("all",g),("new_sites",g[g.split=="test"]),("new_sites_dates",g[(g.split=="test")&g.heldout_date])]:
                q=q0.dropna(subset=["cloud_normalized_proxy_g_m3"])
                a=dict(rows=len(q),sites=int(q.site.nunique()),days=int(q.day.nunique()),original_rows=len(q0),models={});r["groups"][name]=a
                y=q.observed_positive_lwc_g_m3.to_numpy()
                for k in ("model_gridmean_lwc_g_m3","cloud_normalized_proxy_g_m3"):
                    v=q[k].to_numpy();delta=v-y
                    rho=spearmanr(y,v).statistic if len(y)>=10 and np.ptp(y)>0 and np.ptp(v)>0 else np.nan
                    a["models"][k]=dict(mae=float(abs(delta).mean()) if len(delta) else None,bias=float(delta.mean()) if len(delta) else None,rho=float(rho) if np.isfinite(rho) else None)
        report["status"]="descriptive_conditional_amount_not_calibrated" 
        d.to_csv(out/"lwc_pairs.csv.gz",index=False)
    report["warning"]="Cloudnet scaled-adiabatic LWC uses radiometer LWP and model thermodynamics; positive retrieval-conditioned point amount differs from coarse gridmean. LWC/cloud_fraction is a proxy, not liquid-only in-cloud LWC. Not fog-water deposition or universal calibration."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.root,a.out)
