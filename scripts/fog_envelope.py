"""Bounds for arbitrary convex mixtures of the three expert probabilities."""
import json
import pandas as pd
import numpy as np

d=pd.read_csv("audit/scores.csv.gz",dtype={"STATION":str},float_precision="round_trip")
x=d[["upwind","calm","cloud"]].to_numpy()
w=d[["wu","ws","wc"]].to_numpy()
assert (w>=0).all()
np.testing.assert_allclose(w.sum(1),1)
np.testing.assert_allclose((w*x).sum(1),d.adaptive)
d["low"]=x.min(1)
d["high"]=x.max(1)
out={}
for k,q in d.groupby("panel"):
    sites=q.groupby("STATION")[["fog","low","high","adaptive","constant","stack_contact"]].mean()
    gap=(sites.fog-sites.high).clip(lower=0)+(sites.low-sites.fog).clip(lower=0)
    mse=(sites.adaptive-sites.fog)**2
    assert (gap**2<=mse+1e-12).all()
    r=dict(bound=float(np.sqrt((gap**2).mean())),fraction=float((gap**2).sum()/mse.sum()),
           weights_sd=q[["wu","ws","wc"]].std().tolist(),
           pair_corr=q[["upwind","calm","cloud"]].corr().values.tolist(),
           avg_abs_change=float(abs(q.constant-q.adaptive).mean()),
           cases=sites[sites.index.isin(["98328099999","96207099999","57776099999"])].to_dict("index"))
    out[k]=r
    print("BOUND",k,json.dumps(r,separators=(",",":"),allow_nan=False))
open("bounds.json","w").write(json.dumps(out,indent=2,allow_nan=False))
