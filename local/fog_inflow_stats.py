"""Resample paired calendar months within years, condition on the observed sites."""
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
x=pd.read_csv("out/spaceyear.csv",parse_dates=["utc"]).dropna(subset=["fog"])
rows=[]
def compare(g,panel):
    month,ix=np.unique(g.utc.dt.strftime("%Y-%m"),return_inverse=True)
    assert len(month)==24
    rng=np.random.default_rng(89)
    w=np.column_stack([rng.multinomial(12,np.ones(12)/12,3000) for i in range(2)])
    def total(a):return w@np.bincount(ix,weights=a,minlength=24)
    y=g.fog
    def ap(v):
        positive=np.unique(v[y==1])
        prec=[]
        for k in positive:
            mass=total(y*(v==k))
            prec.append(mass*total(y*(v>=k))/np.maximum(1,total(v>=k)))
        return np.sum(prec,axis=0)/total(y)
    def ratio(a):
        return pd.DataFrame({s:total(a*(g.station==s))/total(g.station==s) for s in g.station.unique()})
    obs=ratio(y)
    def calc(key):
        v=g[key]
        h=g[key+"_hit"]
        pred=ratio(h if key in ["adaptive","raw"] else v)
        return dict(AP=ap(v),BA=.5*(total(h*y)/total(y)+1-total(h*(1-y))/total(1-y)),
            UnzenAbs=100*(pred.Unzen-obs.Unzen).abs(),MAE=100*(pred-obs).abs().mean(axis=1),rho=pred.rank(axis=1).corrwith(obs.rank(axis=1),axis=1))
    base=calc("inflow")
    for ref in ["raw","terrain","split10","horizontal","slope","equal","openRidge","neutral","zeroW"]:
        for k,a in calc(ref).items():
            diff=base[k]-a
            rows.append(dict(panel=panel,ref=ref,metric=k,valid=np.isfinite(diff).sum(),
                low=np.nanquantile(diff,.025),high=np.nanquantile(diff,.975)))
for panel,g in [("mountains",x[x.station.isin(["Aso","Unzen"])]),("five",x)]:
    g=g[g.groupby("utc").station.transform("size")==g.station.nunique()].copy()
    compare(g,panel)
pd.DataFrame(rows).to_csv("out/intervals.csv",index=False)
print(pd.DataFrame(rows))
