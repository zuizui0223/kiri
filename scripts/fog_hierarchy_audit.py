"""Verify timing, station-error distribution and archived mixture bounds."""
import json
import numpy as np
import pandas as pd

def read(path):
    return pd.read_csv(path+"/scores.csv.gz",dtype={"STATION":str},float_precision="round_trip")

a,b=read("current"),read("audit")
keys=["STATION","slot","panel","fog"]
b["low"]=b[["upwind","calm","cloud"]].min(axis=1)
b["high"]=b[["upwind","calm","cloud"]].max(axis=1)
d=a.merge(b[keys+["low","high","stack_contact"]],on=keys,suffixes=("","_old"),validate="one_to_one")
assert len(d)==len(a)==len(b)
out={}
for panel,g in d.groupby("panel"):
    site=g.groupby("STATION")
    r={"max_refit_delta":float(abs(g.stack_contact-g.stack_contact_old).max())}
    for k in ["linear","neural","intercept"]:
        z=np.log(g[k]/(1-g[k]))-np.log(g.stack_contact/(1-g.stack_contact))
        by=z.groupby(g.STATION)
        err=float((by.max()-by.min()).max())
        assert err<1e-7
        r[k+"_shift_spread"]=err
    s=site[["fog","stack_contact","neural","linear","low","high"]].mean()
    for k in ["neural","linear"]:
        gain=(s.fog-s.stack_contact)**2-(s.fog-s[k])**2
        leave=(gain.sum()-gain)/(len(s)-1)
        outside=(s[k]<s.low)|(s[k]>s.high)
        r[k]=dict(sites=len(s),better=int((gain>0).sum()),outside=int(outside.sum()),
             better_outside=int((outside&(gain>0)).sum()),leave_min=float(leave.min()),leave_max=float(leave.max()),
             mae=float(abs(s.fog-s[k]).mean()),base_mae=float(abs(s.fog-s.stack_contact).mean()))
    out[panel]=r
    print("BOUND",panel,json.dumps(r,separators=(",",":")))
open("bounds.json","w").write(json.dumps(out,indent=2,allow_nan=False))
