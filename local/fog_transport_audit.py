"""Post-run diagnostics on matched, held-out observations."""
import pandas as pd
d=pd.read_csv("out/spaceyear.csv")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score
a=pd.read_csv("out/all.csv")
for (_,yr),t in a.groupby(["station","year"]):
    train=a[(a.year!=yr)&a.station.ne(t.station.iloc[0])&a.symbol.isin([0,1,2])]
    X=train[["raw","opt_horizontal","rain_opt"]].values
    s=StandardScaler().fit(X)
    m=LogisticRegression(C=.1,max_iter=500).fit(s.transform(X),train.symbol)
    for k in ["horizontal","transport","link","evap","lee"]:
        p=m.predict_proba(s.transform(t[["raw","opt_"+k,"rain_opt"]].values))[:,2]
        a.loc[t.index,"fixed_"+k]=p
delta=abs(a.fixed_horizontal-a.horizontal).max()
print("max replay delta",delta)
assert delta<1e-4
d=d.merge(a[["station","utc"]+[k for k in a if k.startswith("fixed_")]],on=["station","utc"],validate="1:1")
rows=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique())]:
    g=d[d.station.isin(stations)].copy()
    g=g[g.groupby("utc").station.transform("size")==len(stations)].copy()
    y=g.fog.eq(1)
    budget=int((~y&g.raw_hit.eq(1)).sum())
    for k in ["split10","inflow","horizontal","transport","link","evap","lee","fixed_link","fixed_evap","fixed_lee","fixed_transport"]:
        h=g[k]>g.loc[~y,k].nlargest(budget+1).min()
        f=g.groupby("station")[["fog",k]].mean()
        rows.append([panel,k,budget,(h&y).sum(),(h&~y).sum(),(h&y&g.station.eq("Unzen")).sum(),average_precision_score(y,g[k]),roc_auc_score(y,g[k]),f.fog.rank().corr(f[k].rank()),100*f[k].Unzen])
    if panel=="mountains":
        g["beyond"]=g.crest-g.zA
        g["connected"]=g.continuity.gt(0)
        g["change"]=g.opt_horizontal-g.opt_transport>1e-6
        g.groupby(["station","fog"]).agg(n=("utc","size"),cloud=("cA",lambda x:(x>0).sum()),connected=("connected","sum"),before=("opt_horizontal",lambda x:(x>0).sum()),after=("opt_transport",lambda x:(x>0).sum()),changed=("change","sum"),ridge=("beyond",lambda x:(x>1).sum()),mean_drop=("descent","mean"),old=("horizontal_hit","sum"),flags=("transport_hit","sum")).to_csv("out/pathways.csv")
pd.DataFrame(rows,columns="panel model budget hits false unzen_hits AP AUC rho unzen".split()).to_csv("out/matched.csv",index=False)
