"""Diagnostic only: matched false alarms and station influence on the frozen predictions."""
import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score
a=pd.read_csv("out/scored.csv.gz")
rows=[];leave=[]
for region,g in [("all",a),*a.groupby("region")]:
    y=g.fog.eq(1)
    budget=int((~y).sum()*.01)
    sites=g.groupby("station")[["fog","lee","direct"]].mean()
    for k in ["raw","horizontal","lee","direct"]:
        cut=g.loc[~y,k].nlargest(budget+1).min()
        high=g[k]>cut
        aps=[average_precision_score(t.fog,t[k]) for _,t in g.groupby("station") if t.fog.sum()>0]
        rows.append([region,k,budget,(high&y).sum(),(high&~y).sum(),len(aps),np.mean(aps)])
    for st in sites.index:
        b=sites.drop(index=st)
        q=g[g.station.ne(st)]
        def metrics(key):
            return [average_precision_score(q.fog,q[key]) if q.fog.sum() else np.nan,b.fog.rank().corr(b[key].rank()) if b.fog.nunique()>1 else np.nan,(b.fog-b[key]).abs().mean()*100]
        leave.append([region,st,*np.subtract(metrics('direct'),metrics('lee'))])
pd.DataFrame(rows,columns="region model budget hits false positive_sites macro_ap".split()).to_csv("out/matched.csv",index=False)
pd.DataFrame(leave,columns="region excluded dAP dRho dMAE".split()).to_csv("out/influence.csv",index=False)
