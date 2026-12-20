"""Post-run diagnostics on matched, held-out observations."""
import pandas as pd
d=pd.read_csv("out/spaceyear.csv")
rows=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique())]:
    g=d[d.station.isin(stations)]
    g=g[g.groupby("utc").station.transform("size")==len(stations)]
    y=g.fog.eq(1)
    budget=int((~y&g.raw_hit.eq(1)).sum())
    for k in ["raw","split10","ground","flat","terrain","aloft","joint"]:
        h=g[k]>g.loc[~y,k].nlargest(budget+1).min()
        rows.append([panel,k,budget,(h&y).sum(),(h&~y).sum(),(h&y&g.station.eq("Unzen")).sum()])
    if panel=="mountains":
        a=g[g.station.eq("Unzen")].copy()
        a["survives"]=a.p_terrain.gt(0)
        a.groupby(["fog","contact","survives"]).agg(n=("utc","size"),previous=("split10_hit","sum"),current=("terrain_hit","sum"),mean_before=("split10","mean"),mean_after=("terrain","mean")).to_csv("out/unzen.csv")
pd.DataFrame(rows,columns="panel model budget hits false unzen_hits".split()).to_csv("out/matched.csv",index=False)

x=pd.read_csv("out/all.csv")
r=[]
for k in ["flat","terrain","wide","narrow","aloft"]:
    err=x[["err"+a+"_"+k for a in "VLF"]].abs()
    r.append([k,len(x),*(err<=1e-6).sum(),(err<=1e-6).all(axis=1).sum(),*err.mean(),*err.max()])
pd.DataFrame(r,columns="model n vapour liquid fraction simultaneous mae_v mae_l mae_f max_v max_l max_f".split()).to_csv("out/balance.csv",index=False)
x["dz"]=x.dem+2-x.z0
x.groupby(["station","symbol"]).agg(n=("utc","size"),dz=("dz","mean"),initial=("c0","mean"),saturated=("sat_terrain","mean"),fog=("p_terrain","mean"),fog_no_lift=("p_flat","mean"),fog_aloft=("p_aloft","mean")).to_csv("out/diagnosis.csv")

from sklearn.metrics import average_precision_score
r=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique())]:
    q=d[d.station.isin(stations)&(d[["errV_terrain","errL_terrain","errF_terrain"]].abs().max(axis=1)<=1e-6)]
    q=q[q.groupby("utc").station.transform("size")==len(stations)]
    for k in ["ground","split10","flat","terrain"]:
        f=q.groupby("station")[["fog",k]].mean()
        r.append([panel,k,len(q),q.fog.sum(),average_precision_score(q.fog,q[k]),f.fog.rank().corr(f[k].rank()),f.fog.Unzen*100,f[k].Unzen*100])
pd.DataFrame(r,columns="panel model n fog AP rho observed_unzen predicted_unzen".split()).to_csv("out/consistent.csv",index=False)
