"""Assess the stability of spatial contrasts across two non-overlapping date panels."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pathlib import Path
Path("out").mkdir(exist_ok=True)
def compare(a,b):
    return float(spearmanr(a,b).statistic)
results={}
for box in range(4):
    f=[pd.read_csv(f"data/p{i}b{box}.csv.gz") for i in [0,1]]
    z=f[0].merge(f[1],on=["cell","pid"],suffixes=("0","1"),validate="one_to_one")
    z=z[(z.n0==36)&(z.n1==36)].copy()
    c=z-z.groupby("cell").transform("mean").reindex(columns=z.columns)
    r=dict(n=len(z),rho=compare(z.y0,z.y1),local=compare(c.y0,c.y1))
    scores=[]
    for cell,g in z.groupby("cell"):
        h=g.height0.values
        i,j=np.where(np.triu(abs(h[:,None]-h)<=50,1))
        v=g[["y0","y1"]].values
        diff=v[i]-v[j]
        d=diff[(abs(diff)>1e-8).all(axis=1)]
        if len(d):scores.append([len(d),np.mean(d[:,0]*d[:,1]>0)])
    r['pairs']=int(np.sum([s[0] for s in scores]))
    r['rank']=np.mean([s[1] for s in scores])
    for panel in ["0","1"]:
        loss=pd.DataFrame({"cell":z.cell})
        for name in ["wind","base","logit"]:
            loss[name]=(z[name+panel]-z["y"+panel]).abs()
        by=loss.groupby("cell").mean()
        delta=by.wind-by.base
        boot=np.random.default_rng(72).choice(delta.values,(5000,len(delta))).mean(axis=1)
        r[panel]=[len(by),float(delta.mean()),*np.quantile(boot,[.025,.975]).tolist(),(delta<0).mean()]
    results[str(box)]=r
    print("RESULT",box,json.dumps(r,separators=(",",":"),allow_nan=False))
Path("out/audit.json").write_text(json.dumps(results,indent=2))
