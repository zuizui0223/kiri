"""Fit temperature and dewpoint errors only, with double exclusion."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score

def rh(t,d):
    return np.clip(100*np.exp(17.67*(d/(243.5+d)-t/(243.5+t))),0,100)

def fit():
    keys=["station","utc"]
    x=pd.read_csv("out/features.csv",parse_dates=["utc"])
    obs=pd.read_csv("inputs/labels.csv",parse_dates=["utc"])
    x=obs.merge(x,on=keys,validate="1:1")
    assert len(x)==len(obs)
    x=x[x.station!="RJCK"].reset_index(drop=True)
    x["year"]=x.utc.dt.year
    x["date"]=x.utc.dt.tz_convert("Asia/Tokyo").dt.date
    for a,b in [("tmpf","oT"),("dwpf","oD")]:
        x[b]=(pd.to_numeric(x[a],errors="coerce")-32)/1.8
    valid=x.oT.between(-30,50)&x.oD.between(-40,50)&(x.oD<=x.oT+0.2)
    x.loc[~valid,["oT","oD"]]=np.nan
    x["oRH"]=rh(x.oT,x.oD)
    x["raw"]=rh(x.t,x.td)
    x["rawT"]=x.t
    x["rawD"]=x.td
    common="t td night wind inv stable sky".split()
    base=common+["dz"]
    v="pool trap vinv depth".split()
    a="flow seaT seaD seaSkin".split()
    m="rise riseT riseD moistLift lee".split()
    designs=dict(weather=common,alt=base,valley=base+v,marine=base+a,mountain=base+m,
                 full=base+v+a+m,noV=base+a+m,noA=base+v+m,noM=base+v+a)
    for name,cols in designs.items():
        for (station,yr),g in x.groupby(["station","year"]):
            train=x[(x.station!=station)&(x.year!=yr)&valid]
            assert len(train)>800
            reg=make_pipeline(StandardScaler(),Ridge(alpha=100.))
            reg.fit(train[cols],train[["oT","oD"]].values-train[["t","td"]].values)
            # Bound transfer by training support only. No held-out observations here.
            features=g[cols].clip(train[cols].min(),train[cols].max(),axis=1)
            errors=train[["oT","oD"]].values-train[["t","td"]].values
            lo,hi=np.quantile(errors,[.01,.99],axis=0)
            t,d=(g[["t","td"]].values+np.clip(reg.predict(features),lo,hi)).T
            x.loc[g.index,name+"T"]=t
            x.loc[g.index,name+"D"]=np.minimum(t,d)
        x[name]=rh(x[name+"T"],x[name+"D"])
    x.to_csv("out/heldout.csv",index=False)
    assert x[['raw','full']].notna().all().all()
    print(x.groupby("station")[["fullT","fullD"]].min())
    return x,["raw"]+list(designs)

def rank(g,k):
    m=g.assign(hit=g[k]>=95).groupby("station")[["hit","fog"]].mean()
    return m.hit.rank().corr(m.fog.rank()) if m.nunique().min()>1 else np.nan

def score(x,models):
    met=[]
    for k in models:
        met.append(dict(model=k,N=x.oRH.count(),T=(x[k+"T"]-x.oT).abs().mean(),
            Td=(x[k+"D"]-x.oD).abs().mean(),RH=(x[k]-x.oRH).abs().mean()))
    weather=pd.DataFrame(met)
    print(weather.to_string(index=False))
    weather.to_csv("out/mae.csv",index=False)
    x=x.dropna(subset=["fog"]).copy()
    same=x.groupby("utc").station.transform("size")==9
    rows=[]
    for group,g in [("all",x),("shared",x[same]),("new",x[x.year==2023]),
                    ("2024",x[x.year==2024]),("2025",x[x.year==2025]),
                    ("night",x[x.utc.dt.hour==18]),("day",x[x.utc.dt.hour!=18])]:
        y=g.fog.eq(1)
        p,n=y.sum(),(~y).sum()
        for k in models:
            flag=g[k]>=95
            tp,fp=(flag&y).sum(),(flag&~y).sum()
            rows.append(dict(group=group,model=k,n=len(g),pos=p,tp=tp,fp=fp,
                BA=.5*(tp/p+1-fp/n) if p*n else np.nan,
                AP=average_precision_score(y,g[k]) if p else np.nan,
                AUC=roc_auc_score(y,g[k]) if p*n else np.nan,rho=rank(g,k)))
    r=pd.DataFrame(rows)
    r.to_csv("out/metrics.csv",index=False)
    print(r.to_string(index=False))
    u=x.assign(base=x.raw>=95,corrected=x.full>=95).groupby("station").agg(
      n=("fog","size"),fog=("fog","sum"),raw=("base","sum"),full=("corrected","sum"))
    print(u)
    u.to_csv("out/sites.csv")
    jack=[]
    for s in u.index:
        g=x[x.station!=s]
        jack.append(dict(omit=s,raw=rank(g,"raw"),full=rank(g,"full")))
    pd.DataFrame(jack).to_csv("out/jack.csv",index=False)
    return x

def paired(g):
    # Resample local dates within years. Identical weights across stations and methods.
    rng=np.random.default_rng(123)
    dates,ix=np.unique(g.date,return_inverse=True)
    W=np.zeros((3000,len(dates)))
    for y in [2023,2024,2025]:
        b=np.array([d.year==y for d in dates])
        W[:,b]=rng.multinomial(b.sum(),np.ones(b.sum())/b.sum(),size=len(W))
    def total(v):return W@np.bincount(ix,weights=v)
    def ranks(v):
        return pd.DataFrame({s:total(v*g.station.eq(s))/total(g.station.eq(s))
             for s in g.station.unique()}).rank(axis=1)
    y=g.fog
    obs=ranks(y)
    a=g.full.ge(95).astype(int)
    rr=obs.corrwith(ranks(a),axis=1)
    def ap(k):
        # Precision at each observed positive score, including ties.
        v=g[k].to_numpy()
        levels=np.unique(v[y.eq(1)])
        p=np.array([total((v>=th)*y) for th in levels])
        n=np.array([total(v>=th) for th in levels])
        mass=np.array([total((v==th)*y) for th in levels])
        return np.sum(np.divide(p,n,out=np.zeros_like(p),where=n>0)*mass,axis=0)/total(y)
    fullap=ap("full")
    results=[]
    for k in ["raw","weather","alt","noV","noA","noM"]:
        b=g[k].ge(95).astype(int)
        ba=.5*(total((a-b)*y)/total(y)-total((a-b)*(1-y))/total(1-y))
        dr=rr-obs.corrwith(ranks(b),axis=1)
        for key,vals in [("BA",ba),("rho",dr),("AP",fullap-ap(k))]:
            lo,hi=np.nanquantile(vals,[.025,.975])
            results.append(dict(reference=k,metric=key,low=lo,high=hi,valid=np.isfinite(vals).sum()))
    print(pd.DataFrame(results))
    pd.DataFrame(results).to_csv("out/intervals.csv",index=False)
if __name__=="__main__":
    paired(score(*fit()))
