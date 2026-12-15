"""Post hoc label-free guard applied to existing site predictions."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
out=Path("audit")
out.mkdir(exist_ok=True)
ids=["98433099999","24959099999","60010099999","89056099999"]
for step in (3,1):
    d=pd.read_csv(f"input/test{step}.csv",dtype={"STATION":str})
    d["dl_guard"]=np.where(d.dist_all>1,d.base,d.annual_neural)
    result={}
    for name,x in d.groupby("panel"):
        for label,g in [("full",x),("omit",x[~x.STATION.isin(ids)])]:
            if label=="omit" and len(g)==len(x):continue
            r={"n":len(g)}
            for flag in (False,True):
                z=g[g.dist_all.gt(1)==flag]
                if len(z):r["far" if flag else "near"]=[len(z),int(z.inside.sum()),float(z.span.mean())]
            b,u=pd.factorize(g.transfer_block)
            w=np.random.default_rng(389).multinomial(len(u),np.ones(len(u))/len(u),size=2000)
            scores={}
            for m in ["base","annual_neural","dl_guard","bb","guard"]:
                e=(g[m]-g.rate)**2
                scores[m]=np.sqrt(w@np.bincount(b,weights=e)/(w@np.bincount(b)))
                r[m]=float(np.sqrt(e.mean()))
            for k,h in [("annual_neural","dl_guard"),("base","dl_guard"),("bb","guard"),("base","guard")]:
                r[k+"-"+h]=np.quantile(scores[k]-scores[h],[.025,.975]).tolist()
            result[name+"_"+label]=r
    print("RESULT",step,json.dumps(result,separators=(",",":"),allow_nan=False))
    (out/f"result{step}.json").write_text(json.dumps(result,indent=2))
