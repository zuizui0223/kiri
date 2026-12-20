"""Post hoc paired transfer: one 1% false-positive budget fitted on the other year."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import average_precision_score
Path("out").mkdir(exist_ok=True)
r=pd.read_csv("out/adaptive10.csv",parse_dates=["utc"]).dropna(subset=["fog"])
models=["raw","parcel","blocked","mixed","both","phase","variable","adaptive","free"]
results=[]
details=[]
for panel,x in [("peaks",r[r.station.isin(["Aso","Unzen"])]),("five",r)]:
    x=x[x.groupby("utc").station.transform("size")==x.station.nunique()].copy()
    for key in models:
        pred=pd.Series(False,index=x.index)
        for year in [2008,2013]:
            test=x.utc.dt.year.eq(year)
            neg=x.loc[~test & x.fog.eq(0),key]
            cut=neg.nlargest(int(len(neg)*.01)+1).iloc[-1]
            pred.loc[test]=x.loc[test,key]>cut
            details.append([panel,key,year,cut,int((pred&test&x.fog.eq(1)).sum()),int((pred&test&x.fog.eq(0)).sum())])
        tab=x.assign(hit=pred).groupby("station")[["fog","hit"]].mean()
        y=x.fog.eq(1)
        results.append(dict(panel=panel,model=key,tp=(pred&y).sum(),fp=(pred&~y).sum(),
            mae=100*(tab.hit-tab.fog).abs().mean(),rho=tab.hit.rank().corr(tab.fog.rank()),
            aso=100*tab.hit.Aso,unzen=100*tab.hit.Unzen))
print(pd.DataFrame(results).to_string(index=False))
pd.DataFrame(results).to_csv("out/transfer.csv",index=False)
pd.DataFrame(details,columns=["panel","model","test_year","threshold","tp","fp"]).to_csv("out/thresholds.csv",index=False)
x=pd.read_csv("out/adaptive10.csv",parse_dates=["utc"]).dropna(subset=["fog"])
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
    def calc(v):
        h=v.ge(95).astype(int)
        pred=ratio(h)
        return dict(AP=ap(v),BA=.5*(total(h*y)/total(y)+1-total(h*(1-y))/total(1-y)),
            UnzenBias=100*(pred.Unzen-obs.Unzen),UnzenAbs=100*(pred.Unzen-obs.Unzen).abs(),MAE=100*(pred-obs).abs().mean(axis=1),rho=pred.rank(axis=1).corrwith(obs.rank(axis=1),axis=1))
    base=calc(g.adaptive)
    for ref in ["raw","parcel","mixed","both","variable","phase"]:
        for k,a in calc(g[ref]).items():
            diff=base[k]-a
            rows.append(dict(panel=panel,ref=ref,metric=k,valid=np.isfinite(diff).sum(),
                low=np.nanquantile(diff,.025),high=np.nanquantile(diff,.975)))
for panel,g in [("mountains",x[x.station.isin(["Aso","Unzen"])]),("five",x)]:
    g=g[g.groupby("utc").station.transform("size")==g.station.nunique()].copy()
    compare(g,panel)
    print(g.groupby("station")[["height","fog","vapor","net","N","scale","effective","both_removed"]].mean())
    print(g.groupby(["station","fog"]).both_liq.agg(["size",lambda a:(a>0).sum(),lambda a:(a>=.05).sum()]))
    print(g.assign(raw=g.raw>=95,flat=g.flat>=95,both=g.both>=95).groupby("station")[["fog","raw","flat","both"]].sum())
pd.DataFrame(rows).to_csv("out/intervals.csv",index=False)
print(pd.DataFrame(rows))
