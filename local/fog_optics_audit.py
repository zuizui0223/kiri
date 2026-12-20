import pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
d=pd.read_csv("out/all.csv").merge(pd.read_csv("base/predictors.csv")[["station","utc","ww"]],on=["station","utc"],validate="1:1")
z=pd.read_csv("out/spaceyear.csv")
rows=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("Unzen",["Unzen"]),("five",d.station.unique())]:
    a=d[d.station.isin(stations)]
    rain=a.ww.isin([51,52,53,61,62,63])
    for label,s in [("liquid_codes",a[(a.symbol==2)|((a.symbol==1)&rain)]),("all_classified",a[a.symbol.isin([0,1,2])])]:
        y=s.symbol==2
        for k in ["hmm","total","split10","physical10"]:
            h=s[k+"_hit"].eq(1)
            rows.append([panel,label,k,len(s),y.sum(),(y&h).sum(),(~y&h).sum(),average_precision_score(y,s[k]),roc_auc_score(y,s[k])])
    if panel=="Unzen":continue
    e=z[z.station.isin(stations)]
    e=e[e.groupby("utc").station.transform("size")==len(stations)]
    y=e.fog.eq(1)
    for k in ["raw","hmm","total","split10","physical10"]:
        cap=int((~y&e.raw_hit.eq(1)).sum())
        h=e[k]>e.loc[~y,k].nlargest(cap+1).min()
        rows.append([panel,"matched_fp",k,len(e),y.sum(),(y&h).sum(),(~y&h).sum(),average_precision_score(y,e[k]),roc_auc_score(y,e[k])])
pd.DataFrame(rows,columns="panel subset model n fog tp fp AP AUC".split()).to_csv("out/audit.csv",index=False)
