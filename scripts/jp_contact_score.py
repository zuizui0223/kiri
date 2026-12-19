"""Audit on common observable cloud scenes. Never impute unobservable as clear."""
import pandas as pd
import numpy as np
from pathlib import Path

def compare(d):
    d = d.copy()
    d["low"] = (d.top<=2000).astype(int)
    for z,name in [("grid_z","grid"),("dem","contact")]:
        d[name] = (d.low.eq(1)&d[z].between(d.base,d.top)).astype(int)
    rows = []
    for name in ["low","grid","contact"]:
        y = d.fog
        pred = d[name]
        s = d.groupby("station")[["fog",name]].mean()
        rho = s.fog.rank().corr(s[name].rank()) if min(s.nunique())>1 else np.nan
        tp = int((y*pred).sum())
        fp = int(((1-y)*pred).sum())
        p = y.sum()
        n = len(y)-p
        rows.append(dict(model=name,N=len(y),sites=len(s),positive=int(p),tp=tp,fp=fp,
            fn=int(p)-tp,tn=int(n)-fp,balanced_accuracy=(tp/p+1-fp/n)/2 if p*n else np.nan,
            rho=rho))
    return pd.DataFrame(rows)

def run(folder):
    raw = pd.read_csv(folder/"reports.csv")
    x = pd.read_csv(folder/"matched.csv")
    assert not x.duplicated(["station","utc"]).any()
    print("raw",len(raw),raw.fog.sum(),"matched",len(x),x.fog.sum())
    print(x.groupby("qf").agg({"top":["min","max","size"],"fog":"sum"}))
    valid = (x.fog.notna() & x.offset_km.le(4) & x.top.between(0,20000)
             & x.dem.between(-50,4000) & x.base.between(-200,5000)
             & x.cover.between(0.01,100) & x.grid_z.notna() & x.base.le(x.top))
    d = x[valid].copy()
    d["hour"] = pd.to_datetime(d.utc,utc=True).dt.hour
    print(d.groupby("station").fog.agg(["size","sum"]))
    results = pd.concat([compare(g).assign(period=k) for k,g in
                         [("all",d),("09JST",d[d.hour==0]),("03JST",d[d.hour==18])]])
    print(results.to_string(index=False))
    results.to_csv(folder/"metrics.csv",index=False)

if __name__=="__main__":
    run(Path("out"))
