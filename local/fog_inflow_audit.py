"""Post-run diagnostics on matched, held-out observations."""
import pandas as pd
d=pd.read_csv("out/spaceyear.csv")
rows=[]
for panel,stations in [("mountains",["Aso","Unzen"]),("five",d.station.unique())]:
    g=d[d.station.isin(stations)]
    g=g[g.groupby("utc").station.transform("size")==len(stations)]
    y=g.fog.eq(1)
    budget=int((~y&g.raw_hit.eq(1)).sum())
    for k in ["raw","split10","terrain","aloft","horizontal","equal","slope","inflow","augmented"]:
        h=g[k]>g.loc[~y,k].nlargest(budget+1).min()
        rows.append([panel,k,budget,(h&y).sum(),(h&~y).sum(),(h&y&g.station.eq("Unzen")).sum()])

    if panel=="mountains":
        g=g.copy()
        g["over"]=g.shield.gt(0)
        g["stable"]=g.N2.gt(0)
        g["dz"]=g.dem+2-g.zsource
        g.groupby(["station","fog"]).agg(n=("utc","size"),mean_source=("zsource","mean"),mean_lift=("dz","mean"),p10=("zsource",lambda v:v.quantile(.1)),p90=("zsource",lambda v:v.quantile(.9)),weight=("weight","mean"),stable=("stable","mean"),blocked=("over","mean"),flags=("inflow_hit","sum"),old=("terrain_hit","sum")).to_csv("out/pathways.csv")
        assert (g.weight<=g.noShield+1e-8).all() and (g.weight<=g.noStable+1e-8).all()
        assert ((g.p_inflow-g.p_slope*g.weight-g.p_horizontal*(1-g.weight)).abs()<1e-7).all()
pd.DataFrame(rows,columns="panel model budget hits false unzen_hits".split()).to_csv("out/matched.csv",index=False)
