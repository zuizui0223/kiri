"""Post hoc class-standardization in the weather-score overlap population."""
def weights(d,key):
    idx = pd.factorize(d[key],sort=True)[0]
    n = idx.max()+1
    return idx,np.random.default_rng(243).multinomial(n,np.full(n,1/n),size=2000)


def interval(x):
    v = x[np.isfinite(x)]
    return [len(v),*np.quantile(v,[.025,.975]).tolist()] if len(v) else None



import pandas as pd
import numpy as np
import json
from pathlib import Path


def standardize(d):
    h = (d.surface_rh_water>=.90).to_numpy().astype(int)
    p = d.risk.to_numpy()
    bins = np.unique(np.floor(np.log(p/(1-p))/.10),return_inverse=True)[1].ravel()
    gain = ((d.tab-d.fog)**2-(d.north-d.fog)**2).to_numpy()
    y = d.fog.to_numpy().astype(int)
    result = {}
    for key in ("transfer_block","day"):
        idx,draws = weights(d,key)
        mat = np.zeros((draws.shape[1],bins.max()+1,2,2,2))
        np.add.at(mat,(idx,bins,h,y),np.column_stack([np.ones(len(y)),gain]))
        vals = []
        for draw in np.array_split(np.vstack([np.ones(len(mat)),draws]),40):
            t = (draw@mat.reshape(len(mat),-1)).reshape(len(draw),-1,2,2,2)
            counts = t[...,0].sum(3)
            mass = counts.min(2)
            w = mass[:,:,None]/np.maximum(1,counts)
            agg = (t*w[:,:,:,None,None]).sum(1)
            n = agg[...,0]
            with np.errstate(invalid="ignore",divide="ignore"):
                means = agg[...,1]/n
                rate = (n[:,:,1]/n.sum(2)).mean(1)
                gap = means[:,1]-means[:,0]
                vals.append(np.column_stack([gap,(1-rate)*gap[:,0]+rate*gap[:,1],rate,
                    (agg[:,1,:,1].sum(1)-agg[:,0,:,1].sum(1))/mass.sum(1)]))
        v = np.concatenate(vals)
        result["point"] = v[0].tolist()
        result[key] = [interval(x) for x in v[1:,:3].T]
    return result


out = Path("std")
out.mkdir(exist_ok=True)
a = pd.read_csv("input/predictions.csv.gz",float_precision="round_trip")
base = json.loads(Path("input/report.json").read_text())
results = {}
for panel,q in a.groupby("panel"):
    for tag,d in [("all",q),("lt1500",q[q.ELEVATION<1500])]:
        k = panel+"/"+tag
        r = standardize(d)
        np.testing.assert_allclose(r["point"][4],base[k]["matches"]["risk0.1"]["delta"],atol=1e-12)
        results[k] = r
print("STD",json.dumps(results,allow_nan=False))
(out/"standardized.json").write_text(json.dumps(results,indent=2,allow_nan=False))
