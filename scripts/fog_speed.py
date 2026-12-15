import pandas as pd
import numpy as np
import json

def data(path):
    d=pd.read_csv(path,dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True)
    return d[d.STATION.eq("57776099999")]

d=data("audit/scores.csv.gz")
q=d.merge(data("raw/surface_route_pairs.csv.gz")[["slot","wind10_ms","fog"]],on=["slot","fog"],validate="one_to_one")
assert len(q)==len(d)
q["grade"]=q.w4050/q.wind10_ms.clip(lower=.5)
a,b=q[q.fog==1],q[q.fog==0]
r={}
for width in [50,100,200]:
    i,j=np.where(abs(a.lcl.to_numpy()[:,None]-b.lcl.to_numpy()[None,:])<=width)
    diff=lambda k:a[k].to_numpy()[i]-b[k].to_numpy()[j]
    for limit in [None,.5]:
        keep=np.ones(len(i),bool) if limit is None else abs(diff("wind10_ms"))<=limit
        row=dict(n=int(keep.sum()),events=len(set(i[keep])),neg=len(set(j[keep])))
        for key in ["wind10_ms","grade","w4050"]:
            x=diff(key)[keep]
            row[key]=float((x>0).mean()+.5*(x==0).mean()) if len(x) else None
        r[str(width)+"_"+str(limit)]=row
print("SPEED",json.dumps(r))
open("check.json","w").write(json.dumps(r,indent=2))
