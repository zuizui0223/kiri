import pandas as pd
import numpy as np
import json,sys

def read(k):
    return pd.read_csv("data/"+k+".csv",dtype={"STATION":str})
a=read("sites3")
b=read("sites1")
l=read("ledger")
ids=["98328099999","96207099999","57776099999"]
cases=l[l.STATION.isin(ids)&l.regime.eq(sys.argv[1])&l.step.eq(3)]
out=dict(cases=cases[["STATION","source","known","total","months","events","eligible","mismatch"]].to_dict("records"))
def describe(x,ref="rate"):
    z=x.annual_neural-x[ref]
    worst=z.abs().idxmax()
    return dict(n=len(x),rmse=[float(np.sqrt(((x[k]-x[ref])**2).mean())) for k in ["base","short_neural","annual_neural"]],
        worst=[str(x.at[worst,"STATION"]),float(x.at[worst,ref]),float(x.at[worst,"annual_neural"]),float(z[worst]**2/(z*z).sum())],
        mae=float(z.abs().mean()))
for k,g in a.groupby("panel"):
    m=g.merge(b[["STATION","rate","annual_neural"]],on="STATION",suffixes=("","_1"),validate="one_to_one")
    if len(m)==0:continue
    r=dict(all3=describe(g),common3=describe(m),common1ref=describe(m,"rate_1"))
    r["common1"]=float(np.sqrt(((m.annual_neural_1-m.rate_1)**2).mean()))
    other=g[~g.STATION.isin(m.STATION)]
    if len(other):r["only3"]=describe(other)
    out[k]=r
print("AUDIT",json.dumps(out,allow_nan=False))
open("audit.json","w").write(json.dumps(out,indent=2,allow_nan=False))
