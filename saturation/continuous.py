"""Post-hoc continuous discrimination, use from extracted evaluation archive."""
import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
x=pd.read_csv("out/matched.csv")
b=x[x.utc.str.startswith("2025") & x.station.ne("RJCK")].copy()
b["floor"]=b.dem<b.grid_z
print(b.groupby("floor").fog.agg(["size","sum"]))
print("same as surface",b.fine.eq(b.surface).sum())
rows=[]
for name,g in [("test",b),("same_times",b[b.groupby("utc").station.transform("size")==9]),("high",b[b.high])]:
    for k in ["surface","lowmax","coarse","fine"]:
        rows.append(dict(group=name,score=k,n=len(g),pos=g.fog.sum(),
          AP=average_precision_score(g.fog,g[k]),AUC=roc_auc_score(g.fog,g[k])))
r=pd.DataFrame(rows)
print(r)
r.to_csv("continuous.csv",index=False)
b.loc[b.fog.eq(1),["station","utc","top","grid_z","dem","surface","coarse","fine","humid"]].to_csv("events.csv",index=False)
