"""Post-run diagnostics on matched, held-out observations."""
import pandas as pd
d=pd.read_csv("out/spaceyear.csv")
rows=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique())]:
    g=d[d.station.isin(stations)]
    g=g[g.groupby("utc").station.transform("size")==len(stations)]
    y=g.fog.eq(1)
    budget=int((~y&g.raw_hit.eq(1)).sum())
    for k in ["raw","split10","level","gate","cover","ground"]:
        h=g[k]>g.loc[~y,k].nlargest(budget+1).min()
        rows.append([panel,k,budget,(h&y).sum(),(h&~y).sum(),(h&y&g.station.eq("Unzen")).sum()])
    if panel=="mountains":
        a=g[g.station.eq("Unzen")].copy()
        a["survives"]=a.groundL.gt(0)
        a.groupby(["fog","contact","survives"]).agg(n=("utc","size"),previous=("split10_hit","sum"),current=("ground_hit","sum"),mean_before=("split10","mean"),mean_after=("ground","mean")).to_csv("out/unzen.csv")
pd.DataFrame(rows,columns="panel model budget hits false unzen_hits".split()).to_csv("out/matched.csv",index=False)
