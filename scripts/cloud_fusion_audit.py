"""Paired annual absolute errors. Same local blocks resampled in both years."""
import numpy as np,pandas as pd,json
from pathlib import Path
d=pd.read_csv("data/sites.csv.gz")
d["block"]=np.floor(d.lat).astype(int)*1000+np.floor(d.lon).astype(int)
r=[]
for yr in (2023,2024):
    for box in range(4):
        path=f"{yr}_{box}.csv.gz"
        a=pd.read_csv("cnn/"+path)
        b=pd.read_csv("linear/"+path)
        assert np.array_equal(a.pid.values,b.pid.values)
        np.testing.assert_allclose(a.obs,b.obs)
        t=a.merge(b[["pid","linear","linear_no_sat"]],on="pid",validate="one_to_one")
        t=t.merge(d[["pid","block","box"]],on="pid",validate="one_to_one")
        assert (t.box==box).all() and len(t)==len(a)
        t["year"]=yr
        r.append(t)
f=pd.concat(r)
out=Path("out")
out.mkdir(exist_ok=True)
res={}
for m in ["no_sat","local","no_cloud","no_vertical","no_dem","simple","linear","linear_no_sat"]:
    # Positive = improvement by full CNN.
    f["delta"]=abs(f[m]-f.obs)-abs(f.full-f.obs)
    by=f.groupby(["box","block"]).delta.agg(["sum","size","mean"])
    rng=np.random.default_rng(2403)
    draws=[]
    for _,g in by.groupby(level=0):
        idx=rng.integers(0,len(g),(5000,len(g)))
        draws.append(g["sum"].values[idx].sum(1)/g["size"].values[idx].sum(1))
    v=np.mean(draws,axis=0)
    cell=f.groupby(["box","cell"]).delta.mean()
    x=f.groupby(["year","box"]).delta.mean()
    res[m]=[x.mean(),*np.quantile(v,[.025,.975]),int((x>0).sum()),int((by["mean"]>0).sum()),len(by),int((cell>0).sum()),len(cell)]
    print("RESULT",m,json.dumps(res[m],separators=(",",":")),flush=True)
(out/"audit.json").write_text(json.dumps(res,indent=2))
