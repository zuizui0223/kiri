from pathlib import Path
import pandas as pd,numpy as np
z=pd.read_csv("tres/out/spaceyear.csv",parse_dates=["utc"])[["station","utc","fog","horizontal"]].merge(pd.read_csv("freqout/predictions.csv",parse_dates=["utc"]),on=["station","utc"],validate="1:1")
intervals=[]
def compare(g,panel):
    rng=np.random.default_rng(89)
    _,ix=np.unique(g.utc.dt.strftime("%Y-%m"),return_inverse=True)
    assert len(np.unique(ix))==24
    w=np.column_stack([rng.multinomial(12,np.ones(12)/12,3000) for i in range(2)])
    def total(a):return w@np.bincount(ix,weights=a,minlength=24)
    y=g.fog
    def bap(v):
        res=0.
        for k in np.unique(v[y==1]):
            res+=total(y*(v==k))*total(y*(v>=k))/np.maximum(1,total(v>=k))
        return res/total(y)
    def ratio(a):
        return pd.DataFrame({st:total(a*(g.station==st))/total(g.station==st) for st in g.station.unique()})
    obs=ratio(y)
    def calc(k):
        p=ratio(g[k])
        return dict(AP=bap(g[k]),UnzenAbs=100*(p.Unzen-obs.Unzen).abs(),MAE=100*(p-obs).abs().mean(axis=1),rho=p.rank(axis=1).corrwith(obs.rank(axis=1),axis=1))
    m=calc(candidate)
    for ref in ["lee","horizontal","satCal","constant"]:
        for k,a in calc(ref).items():
            q=m[k]-a
            intervals.append([candidate,panel,ref,k,np.isfinite(q).sum(),*np.nanquantile(q,[.025,.975])])
for candidate in ["direct","strong"]:
 for panel,st in [("mountains",["Aso","Unzen"]),("five",z.station.unique())]:
    e=z[z.station.isin(st)]
    e=e[e.groupby("utc").station.transform("size")==len(st)]
    assert len(e)==(2484 if panel=="mountains" else 6080)
    compare(e,panel)

pd.DataFrame(intervals,columns="model panel ref metric valid low high".split()).to_csv("freqout/extra_intervals.csv",index=False)