"""Separate event timing from site frequency on fixed station/observed-hour support."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
x=pd.read_csv("input/predictions.csv.gz").dropna(subset=["fog"]).reset_index(drop=True)
pref="fog_blocked_full_"
for k in ["raw","budget","heat_only","no_local_rad","basin15"]:
    x[k]=x[pref+k].clip(1e-8,1-1e-8)
assert set(x.year)=={2022,2024,2025} and not x.duplicated(["station","utc"]).any()
x["eligible"]=(x.area>0)
keys=["year","region","station"]
s=x.groupby(keys,sort=False).agg(n=("fog","size"),events=("fog","sum"),raw=("raw","mean"),budget=("budget","mean"),basin=("basin15","first"),eligible=("eligible","first")).reset_index()
s["contrast"]=logit(s.budget)-logit(s.raw)
s["lograw"]=logit(s.raw)
# Fit binomial station-year rate calibration only on 2022 other regions.
# Penalty shrinks slope to 1, terrain contrasts to zero. No outcomes from target region or year.
def calibrate(train,test,names):
    mu=train[names].mean(); sd=train[names].std().clip(lower=1e-6)
    def matrix(t):
        return np.column_stack([np.ones(len(t)),t.lograw,(t[names]-mu)/sd])
    X=matrix(train); Z=matrix(test); n=train.n.to_numpy();y=train.events.to_numpy()
    prior=np.array([0.,1.,*([0.]*len(names))]);pen=np.array([.01,2.,*([4.]*len(names))])
    def obj(b):
        z=X@b; diff=b-prior
        return np.sum(n*np.logaddexp(0,z)-y*z)+.5*np.sum(pen*diff**2),X.T@(n*expit(z)-y)+pen*diff
    fit=minimize(obj,prior,jac=True,method="L-BFGS-B",bounds=[(-20,20),(0,4),*([(-4,4)]*len(names))],options={"maxiter":1000,"ftol":1e-12})
    assert fit.success,fit.message
    return expit(Z@fit.x), fit.x, mu,sd
models={"base":[],"contrast":["contrast"],"basin":["basin"],"both":["contrast","basin"]}
coef=[]
for reg,t in s.groupby("region"):
    tr=s[(s.year==2022)&(s.region!=reg)]
    for v,names in models.items():
        pr,b,mu,sd=calibrate(tr,t,names);s.loc[t.index,"target_"+v]=pr
        coef.append(dict(region=reg,variant=v,train_events=tr.events.sum(),intercept=b[0],raw_slope=b[1],**{name:b[i+2] for i,name in enumerate(names)}))
pd.DataFrame(coef).to_csv(out/"attribution_coefficients.csv",index=False)
assert np.isfinite(s[["contrast","basin"]]).all().all()
x=x.merge(s[keys+["target_"+v for v in models]],on=keys,validate="m:1",sort=False)
def reconcile(p,target):
    z=logit(p);lo=-40.;hi=40.
    target=np.clip(target,1e-8,1-1e-8)
    for _ in range(55):
        mid=(lo+hi)/2
        if expit(z+mid).mean()<target:lo=mid
        else:hi=mid
    q=expit(z+(lo+hi)/2)
    assert abs(q.mean()-target)<1e-10
    return q
for _,t in x.groupby(keys,sort=False):
    for v in models:
        x.loc[t.index,v+"_p"]=reconcile(t.raw.to_numpy(),t["target_"+v].mean())
s["obs"]=s.events/s.n
def corr(t,v):
    return t.obs.corr(t["target_"+v],method="spearman") if t.obs.nunique()>1 and t["target_"+v].nunique()>1 else np.nan
def macro(t,v):
    return np.nanmean([corr(g,v) for _,g in t.groupby("region")])
rows=[];ci=[];rng=np.random.default_rng(20261223)
for year in [2024,2025]:
    z=x[x.year==year]
    for group,t in [("all",z),("no_north",z[z.region!="north"]),("eligible",z[z.eligible]),("other",z[~z.eligible]),*z.groupby("region")]:
        q=s[(s.year==year)&s.station.isin(t.station.unique())].copy()
        for v in models:
            rows.append(dict(year=year,group=group,variant=v,stations=len(q),events=q.events.sum(),AP=ap(t.fog,t[v+"_p"]) if t.fog.nunique()==2 else np.nan,AUC=auc(t.fog,t[v+"_p"]) if t.fog.nunique()==2 else np.nan,macro_rho=macro(q,v),rho=corr(q,v),mae=100*abs(q.obs-q["target_"+v]).mean(),bias=100*(q["target_"+v]-q.obs).mean()))
        if group not in ["all","no_north","eligible"]:continue
        gs=[g.index.to_numpy() for _,g in q.groupby("region")]
        d={v:[] for v in models if v!="base"}
        # Region-stratified station bootstrap retains regional composition; macro ranks
        # evaluated only where both labels and scores vary in resample.
        for _ in range(500):
            u=q.loc[np.concatenate([rng.choice(g,len(g),replace=True) for g in gs])]
            for v in d:
                d[v].append([macro(u,v)-macro(u,"base"),100*(abs(u.obs-u["target_"+v])-abs(u.obs-u.target_base)).mean()])
        for v,a0 in d.items():
            for j,metric in enumerate(["macro_rho","MAE"]):
                vals=np.asarray(a0)[:,j]; vals=vals[np.isfinite(vals)]
                ci.append(dict(year=year,group=group,variant=v,comparison="base",metric=metric,lower=np.quantile(vals,.025) if len(vals) else np.nan,upper=np.quantile(vals,.975) if len(vals) else np.nan,valid=len(vals)))
pd.DataFrame(rows).to_csv(out/"attribution_scores.csv",index=False)
pd.DataFrame(ci).to_csv(out/"attribution_intervals.csv",index=False)
s.to_csv(out/"attribution_sites.csv",index=False)
print(pd.DataFrame(rows).query("group in ['all','no_north','eligible']").to_string(index=False))
