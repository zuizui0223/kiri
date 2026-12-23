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
def calibrate(train,test,local):
    names=["contrast","basin"] if local else []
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
coef=[]
for reg,t in s.groupby("region"):
    tr=s[(s.year==2022)&(s.region!=reg)]
    assert len(tr) and tr.events.sum()>0 and not (tr.region==reg).any()
    for local,col in [(False,"target_base"),(True,"target_local")]:
        y,b,mu,sd=calibrate(tr,t,local)
        s.loc[t.index,col]=y
        coef.append(dict(region=reg,model=col,train_year=2022,train_stations=len(tr),train_events=tr.events.sum(),intercept=b[0],raw_slope=b[1],contrast_coef=b[2] if local else 0,basin_coef=b[3] if local else 0,contrast_mean=mu.get("contrast",0),contrast_sd=sd.get("contrast",1),basin_mean=mu.get("basin",0),basin_sd=sd.get("basin",1)))
pd.DataFrame(coef).to_csv(out/"coefficients.csv",index=False)
x=x.merge(s[keys+["target_base","target_local"]],on=keys,validate="m:1",sort=False)
# Shift log odds by one site-year intercept such that mean exactly equals target.
# This never changes within-site event ordering; it removes between-site rate distortions.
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
variants={
  "raw":("raw",None),"budget":("budget",None),
  "timing_only":("budget","raw"),
  "recal_raw":("raw","target_base"),
  "recal_timing":("budget","target_base"),
  "local_rank":("raw","target_local"),
  "joint":("budget","target_local"),
  "no_rad_timing":("no_local_rad","target_base"),
  "heat_timing":("heat_only","target_base"),
}
for _,t in x.groupby(keys,sort=False):
    for name,(p,tar) in variants.items():
        if tar is not None:
            x.loc[t.index,name]=reconcile(t[p].to_numpy(),t[tar].mean())
assert np.allclose(x.groupby(keys).timing_only.mean(),x.groupby(keys).raw.mean(),atol=1e-10)
assert np.allclose(x.groupby(keys).recal_timing.mean(),x.groupby(keys).recal_raw.mean(),atol=1e-10)
# At inference rate reconciliation uses the unlabeled model prediction series on evaluation support.
# Within-site metrics use only stations with both positive and negative cases.
rows=[]; site_rows=[];ci=[]
for (year,region,station),t in x.groupby(keys):
    d=dict(year=year,region=region,station=station,n=len(t),events=t.fog.sum(),eligible=t.eligible.iloc[0])
    for v in variants:
        d[v+"_freq"]=t[v].mean()
        d[v+"_AP"]=ap(t.fog,t[v]) if t.fog.nunique()==2 else np.nan
        d[v+"_AUC"]=auc(t.fog,t[v]) if t.fog.nunique()==2 else np.nan
    site_rows.append(d)
ss=pd.DataFrame(site_rows);ss["obs"]=ss.events/ss.n
ss.to_csv(out/"sites.csv",index=False)
def corr(t,v):
    return t.obs.corr(t[v+"_freq"],method="spearman") if t.obs.nunique()>1 and t[v+"_freq"].nunique()>1 else np.nan
def macro(t,v):
    return np.nanmean([corr(g,v) for _,g in t.groupby("region")])
rng=np.random.default_rng(20261223)
for year,z in x.groupby("year"):
    for group,t in [("all",z),("eligible",z[z.eligible]),("other",z[~z.eligible]),*z.groupby("region")]:
        a=ss[(ss.year==year)&ss.station.isin(t.station.unique())].reset_index(drop=True)
        for v in variants:
            rows.append(dict(year=year,group=group,variant=v,n=len(t),stations=len(a),events=t.fog.sum(),AP=ap(t.fog,t[v]) if t.fog.nunique()==2 else np.nan,AUC=auc(t.fog,t[v]) if t.fog.nunique()==2 else np.nan,site_AP=a[v+"_AP"].mean(),site_AUC=a[v+"_AUC"].mean(),event_sites=a[v+"_AP"].count(),rho=corr(a,v),macro_rho=macro(a,v),mae=100*np.mean(abs(a.obs-a[v+"_freq"])),bias=100*np.mean(a[v+"_freq"]-a.obs)))
        if group not in ["all","eligible"]:continue
        # Cluster bootstrap is paired; resample stations and keep each complete time series.
        gs=[g.index.to_numpy() for _,g in t.groupby("station")]
        ids={k:i for i,k in enumerate(a.station)}
        ag=np.array([ids[k] for k,_ in t.groupby("station")])
        pairs=[("timing_only","raw"),("recal_timing","recal_raw"),("local_rank","recal_raw"),("joint","recal_raw")]
        vv={v:x[v].to_numpy() for v in variants}; yy=x.fog.to_numpy()
        accum={p:[] for p in pairs}
        for _ in range(200):
            j=rng.integers(0,len(gs),len(gs));idx=np.concatenate([gs[k] for k in j]);b=a.iloc[ag[j]]
            if len(np.unique(yy[idx]))<2:continue
            for p,q in pairs:
                accum[p,q].append([ap(yy[idx],vv[p][idx])-ap(yy[idx],vv[q][idx]),corr(b,p)-corr(b,q),100*np.mean(abs(b.obs-b[p+"_freq"])-abs(b.obs-b[q+"_freq"])),np.nanmean(b[p+"_AP"]-b[q+"_AP"])])
        for (p,q),vals in accum.items():
            for k,metric in enumerate(["AP","rho","MAE","site_AP"]):
                v=np.asarray(vals)[:,k];v=v[np.isfinite(v)]
                ci.append(dict(year=year,group=group,variant=p,comparison=q,metric=metric,lower=np.quantile(v,.025) if len(v) else np.nan,upper=np.quantile(v,.975) if len(v) else np.nan,valid=len(v)))
pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)
pd.DataFrame(ci).to_csv(out/"intervals.csv",index=False)
x[keys+["utc","fog","eligible",*variants]].to_csv(out/"predictions.csv.gz",index=False)
print(pd.DataFrame(rows).query("group in ['all','eligible']")[["year","group","variant","AP","site_AP","macro_rho","mae"]].to_string(index=False))
