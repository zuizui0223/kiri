"""Idealized liquid-water parcel with latent heating and exponential fallout."""
import numpy as np
from pathlib import Path
import pandas as pd

def es(t):
    return 611.2*np.exp(17.67*(t-273.15)/(t-29.65))

def mix(t,p):
    e=es(t)
    return .622*e/(p-e)

def move(z,t,d,p,tau=1800):
    # kg/kg dry air. Hydrostatic pressure and dry-static-energy change, then saturation adjustment.
    vap=mix(np.minimum(t,d),p)
    start=vap.copy()
    liquid=np.zeros_like(t)
    lost=liquid.copy()
    formed=liquid.copy()
    maxliq=liquid.copy()
    retention=np.exp(-3600/(len(z)-1)/tau)
    for dz in np.diff(z,axis=0):
        p=p*np.exp(-9.80665*dz/(287.05*t))
        dry=t-9.80665/1004*dz
        total=vap+liquid
        # Solve l=max(0,total-ws(Tdry+L/cp*(l-l_old),p)).
        cold=dry-2490*liquid
        l=np.zeros_like(liquid)
        ix=total>mix(cold,p)
        if ix.any():
            c,pi,s=cold[ix],p[ix],total[ix]
            b=liquid[ix]
            for _ in range(5):
                temp=c+2490*b
                q=mix(temp,pi)
                slope=q*(1+q/.622)*17.67*243.5/(temp-29.65)**2
                b=np.clip(b-(b+q-s)/(1+2490*slope),0,s)
            l[ix]=b
        t=cold+2490*l
        vap=total-l
        formed+=np.maximum(l-liquid,0)
        lost+=l*(1-retention)
        liquid=l*retention
        maxliq=np.maximum(maxliq,liquid)
    assert np.allclose(start,vap+liquid+lost,atol=1e-10,rtol=0)
    assert (vap-mix(t,p)).max()<1e-7
    # Relative humidity below saturation. Retained liquid breaks saturated ties.
    score=100*p*(vap+liquid)/(.622+vap+liquid)/es(t)
    return score,1000*liquid,1000*formed,1000*lost,1000*maxliq,t

def test():
    a=lambda v:np.array([v],float)
    b=lambda h:np.array(h,float)[:,None]
    args=a(288),a(287),a(100000)
    up=move(b([0,100,200,300]),*args)
    assert up[1]>0 and up[5]<288
    flat=move(b([0,0]),*args)
    assert flat[1]==0 and np.isclose(flat[0],100*es(a(287))/es(a(288)))
    back=move(b([0,150,300,150,0]),*args,tau=np.inf)
    assert back[1]==0 and np.isclose(back[5],288)
    assert move(b([0,300,0]),*args)[0]<flat[0]
    print("parcel tests passed")

def predict():
    r=pd.read_csv("paths/paths.csv",parse_dates=["utc"])
    z=np.load("paths/height.npz")["z"].astype(float)
    t,d,p=[r[k].values for k in ["sourceT","sourceD","sourceP"]]
    r["raw"]=np.minimum(100,100*es(r.td)/es(r.t))
    r["local"]=np.minimum(100,100*es(r.localD)/es(r.localT))
    r["flat"]=np.minimum(100,100*es(d)/es(t))
    r["vapor"]=1000*mix(np.minimum(d,t),p)
    r["net"]=z[-1]-z[0]
    r["ascent"]=np.maximum(np.diff(z,axis=0),0).sum(0)
    r["descent"]=r.ascent-r.net
    r["upslope"]=(r.net>=30)&(r.distance>=7200)
    for k,a in zip(["parcel","water","formed","lost","peak","endT"],move(z,t,d,p)):
        r[k]=a
    r["reversible"]=move(z,t,d,p,np.inf)[0]
    r["combined"]=(r.raw+r.parcel)/2
    r["horizontal"]=(r.raw+r.flat)/2
    r["liquid"]=r.water>=.05
    return r

from sklearn.metrics import roc_auc_score,average_precision_score
def paired(g,model):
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
    a=g[model].ge(95).astype(int)
    rr=obs.corrwith(ranks(a),axis=1)
    def ap(k):
        # Precision at each observed positive score, including ties.
        v=g[k].to_numpy()
        levels=np.unique(v[y.eq(1)])
        p=np.array([total((v>=th)*y) for th in levels])
        n=np.array([total(v>=th) for th in levels])
        mass=np.array([total((v==th)*y) for th in levels])
        return np.sum(np.divide(p,n,out=np.zeros_like(p),where=n>0)*mass,axis=0)/total(y)
    fullap=ap(model)
    results=[]
    for k in ["raw","flat" if model=="parcel" else "horizontal"]:
        b=g[k].ge(95).astype(int)
        ba=.5*(total((a-b)*y)/total(y)-total((a-b)*(1-y))/total(1-y))
        dr=rr-obs.corrwith(ranks(b),axis=1)
        for key,vals in [("BA",ba),("rho",dr),("AP",fullap-ap(k))]:
            lo,hi=np.nanquantile(vals,[.025,.975])
            results.append(dict(reference=k,metric=key,low=lo,high=hi,valid=np.isfinite(vals).sum()))
    print(pd.DataFrame(results))
    pd.DataFrame(results).to_csv(f"out/{model}_intervals.csv",index=False)

def score(r):
    Path("out").mkdir(exist_ok=True)
    obs=pd.read_csv("land/labels.csv",parse_dates=["utc"])
    x=r.merge(obs,on=["station","utc"],validate="1:1").dropna(subset=["fog"]).copy()
    x["date"]=x.utc.dt.tz_convert("Asia/Tokyo").dt.date
    assert len(x)==3673 and x.fog.sum()==24
    x.to_csv("out/heldout.csv",index=False)
    x[x.fog.eq(1)].to_csv("out/fog.csv",index=False)
    print(x.groupby("station")[["net","distance","upslope","vapor","formed","water"]].mean())
    print("wet cases",x.groupby(["upslope",x.fog.eq(1)])[["vapor","formed","water"]].mean())
    rows=[]
    for name,g in [("all",x),("upslope",x[x.upslope]),("downslope",x[x.net<=-30]),
                   ("shared",x[x.groupby("utc").station.transform("size")==9]),
                   ("day",x[x.utc.dt.hour!=18]),("night",x[x.utc.dt.hour==18])]+[
                        (str(y),x[x.utc.dt.year==y]) for y in (2023,2024,2025)]:
        y=g.fog.eq(1)
        p,n=y.sum(),(~y).sum()
        budget=((g.raw>=95)&~y).sum()
        for k in ["raw","local","flat","parcel","reversible","horizontal","combined","liquid"]:
            flag=g[k]>=95 if k!="liquid" else g.liquid
            t,f=(flag&y).sum(),(flag&~y).sum()
            score=g[k] if k!="liquid" else g.water
            h=g.assign(hit=flag).groupby("station")[["fog","hit"]].mean()
            rho=h.hit.rank().corr(h.fog.rank()) if h.nunique().min()>1 else np.nan
            cut=score[~y].nlargest(budget+1).iloc[-1] if n else np.inf
            rows.append(dict(group=name,model=k,N=len(g),sites=len(h),positive=p,tp=t,fp=f,
                       BA=(t/p+1-f/n)/2 if p*n else np.nan,
                       AP=average_precision_score(y,score) if p else np.nan,
                       AUC=roc_auc_score(y,score) if p*n else np.nan,rho=rho,
                       budgetTP=((score>cut)&y).sum(),budgetFP=((score>cut)&~y).sum()))
    m=pd.DataFrame(rows)
    print(m.to_string(index=False))
    m.to_csv("out/metrics.csv",index=False)
    assert m.iloc[0].tp==9 and m.iloc[0].fp==181
    counts=x.assign(baseline=x.raw>=95,advected=x.flat>=95,cloud=x.parcel>=95,
                    blend=x.combined>=95).groupby("station")
    counts[["fog","baseline","advected","cloud","blend","liquid","upslope"]].sum().assign(n=counts.size()).to_csv("out/stations.csv")
    for k in ["parcel","combined"]:paired(x,k)

if __name__=="__main__":
    test()
    score(predict())
