from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
sites=pd.read_csv("stations/new_sites.csv")
obs=pd.read_csv("stations/new_obs.csv.gz");obs["_obs_order"]=np.arange(len(obs));obs["utc"]=pd.to_datetime(obs.utc,format="mixed")
assert not obs.duplicated(["station","utc"]).any()
files=sorted(Path("weather").glob("weather*.csv.gz"));assert len(files)==48
w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);w["utc"]=pd.to_datetime(w.utc,format="mixed")
assert not w.duplicated(["station","utc"]).any()
assert len(w)==len(sites)*731*2
x=w.merge(sites,on="station",validate="m:1").merge(pd.read_csv("terrain/terrain.csv"),on="station",validate="m:1").merge(pd.read_csv("terrain/cv_geometry.csv"),on="station",validate="m:1")
n=x.merge(obs,on=["station","utc"],how="left",validate="1:1",indicator=True)
assert (n._merge=="both").sum()==len(obs)
n["year"]=n.utc.dt.year;n["eligible"]=n.area>0
assert set(n.year)=={2021,2024}
n["hour"]=(n.utc.dt.hour==6).astype(int);n["sin"]=np.sin(2*np.pi*n.utc.dt.dayofyear/365.25);n["cos"]=np.cos(2*np.pi*n.utc.dt.dayofyear/365.25)
c=pd.read_csv("prior/coefficients.csv");cal=pd.read_csv("frequency/coefficients.csv");att=pd.read_csv("attribution/attribution_coefficients.csv")
def feature(t,v):
    x=pd.DataFrame(index=t.index)
    x["RH90"]=np.maximum(0,t[v+"_RH"]-90);x["rh_dry"]=np.maximum(0,90-t[v+"_RH"])
    x["log_deficit"]=np.log1p(t[v+"_deficit"].clip(lower=0))
    for f in ["hour","sin","cos"]:x[f]=t[f]
    x["log_dawn"]=np.log1p(t[v+"_dawn"].clip(lower=0))
    x["sat_fraction"]=t[v+"_sat_fraction"]
    x["log_dry_rate"]=np.log1p(t[v+"_dry_rate"].clip(lower=0))
    return x

# All four Japanese geographic-block models predict every Korean station.
# Average fixed fold-specific probabilities AFTER fixed frequency calibration.
folds=["central","north","northeast","southwest"]
variants=["raw","budget","timing_only","recal_raw","contrast","both_exact","joint_exact","both_geom","joint_geom"]
def reconcile(p,target):
    z=logit(np.clip(p,1e-8,1-1e-8));lo=-40.;hi=40.
    target=np.clip(target,1e-8,1-1e-8)
    for _ in range(55):
        mid=(lo+hi)/2
        if expit(z+mid).mean()<target:lo=mid
        else:hi=mid
    q=expit(z+(lo+hi)/2)
    assert abs(q.mean()-target)<1e-9
    return q
# Corrected Japan-only geometry calibration: derive rate features from separate geometry column.
from scipy.optimize import minimize
j=pd.read_csv("japan_cv/predictions.csv.gz").dropna(subset=["fog"]).copy()
j["raw"]=j.fog_blocked_full_raw.clip(1e-8,1-1e-8)
j["budget"]=j.fog_blocked_full_budget.clip(1e-8,1-1e-8)
j["basin_prob"]=j.fog_blocked_full_basin15.clip(1e-8,1-1e-8)
js=j.groupby(["year","region","station"],sort=False).agg(n=("fog","size"),events=("fog","sum"),raw=("raw","mean"),budget=("budget","mean"),geom=("basin15","first"),legacy=("basin_prob","first")).reset_index()
js["contrast"]=logit(js.budget)-logit(js.raw);js["lograw"]=logit(js.raw)
gc={}
for reg in folds:
    t=js[(js.year==2022)&(js.region!=reg)]
    names=["contrast","geom"];mu=t[names].mean();sd=t[names].std().clip(lower=1e-6)
    X=np.column_stack([np.ones(len(t)),t.lograw,(t[names]-mu)/sd]); nn=t.n.to_numpy(); y=t.events.to_numpy()
    prior=np.array([0.,1.,0.,0.]);pen=np.array([.01,2.,4.,4.])
    def obj(b):
        z=X@b;d=b-prior
        return np.sum(nn*np.logaddexp(0,z)-y*z)+.5*np.sum(pen*d**2),X.T@(nn*expit(z)-y)+pen*d
    fit=minimize(obj,prior,jac=True,method="L-BFGS-B",bounds=[(-20,20),(0,4),(-4,4),(-4,4)],options={"maxiter":1000,"ftol":1e-12})
    assert fit.success
    # Audit original model input: probability at first available record, not geom.
    old=cal[(cal.region==reg)&(cal.model=="target_local")].iloc[0]
    assert abs(t.legacy.mean()-old.basin_mean)<1e-8 and abs(t.legacy.std()-old.basin_sd)<1e-8
    assert abs(t.contrast.mean()-old.contrast_mean)<1e-8 and abs(t.contrast.std()-old.contrast_sd)<1e-8
    gc[reg]=(fit.x,mu,sd)
pd.DataFrame([dict(region=r,intercept=b[0],raw_slope=b[1],contrast_coef=b[2],geom_coef=b[3],contrast_mean=m.contrast,contrast_sd=d.contrast,geom_mean=m.geom,geom_sd=d.geom) for r,(b,m,d) in gc.items()]).to_csv(out/"corrected_geometry_coefficients.csv",index=False)

preds=[]
for fold in folds:
    cc=c[(c.outcome=="fog")&(c.split=="fog_blocked_")&(c.region==fold)&(c.model=="full")]
    assert len(cc)>0
    base=cal[(cal.region==fold)&(cal.model=="target_base")].iloc[0]
    local=cal[(cal.region==fold)&(cal.model=="target_local")].iloc[0]
    contrast=att[(att.region==fold)&(att.variant=="contrast")].iloc[0]
    both=att[(att.region==fold)&(att.variant=="both")].iloc[0]
    assert np.allclose([both.intercept,both.raw_slope,both.contrast,both.basin],[local.intercept,local.raw_slope,local.contrast_coef,local.basin_coef],rtol=1e-5)
    z=n[["station","utc","year","region","eligible","fog","basin15","_obs_order"]].copy()
    for v in ["raw","budget","basin15"]:
        X=feature(n,v)[cc.feature.tolist()].values
        z["basin_prob" if v=="basin15" else v]=expit(((X-cc["mean"].values)/cc.sd.values)@cc.coef.values+cc.intercept.iloc[0]).clip(1e-8,1-1e-8)
    for support in ["observed","scheduled"]:
        t=z[z.fog.notna()].copy() if support=="observed" else z.copy()
        for _,q in t.groupby(["year","station"],sort=False):
            r=q.raw.to_numpy();b=q.budget.to_numpy()
            mr=r.mean();mb=b.mean();lr=logit(mr);diff=logit(mb)-lr
            dc=(diff-local.contrast_mean)/local.contrast_sd
            legacy=q.sort_values("_obs_order" if support=="observed" else "utc").basin_prob.iloc[0]
            bc=(legacy-local.basin_mean)/local.basin_sd
            gb,gm,gs=gc[fold]
            gtarget=expit(gb[0]+gb[1]*lr+gb[2]*(diff-gm.contrast)/gs.contrast+gb[3]*(q.basin15.iloc[0]-gm.geom)/gs.geom)
            btarget=expit(base.intercept+base.raw_slope*lr)
            ctarget=expit(contrast.intercept+contrast.raw_slope*lr+contrast.contrast*dc)
            ltarget=expit(local.intercept+local.raw_slope*lr+local.contrast_coef*dc+local.basin_coef*bc)
            for key,p,target in [("timing_only",b,mr),("recal_raw",r,btarget),("contrast",r,ctarget),("both_exact",r,ltarget),("joint_exact",b,ltarget),("both_geom",r,gtarget),("joint_geom",b,gtarget)]:
                t.loc[q.index,key]=reconcile(p,target)
        t=t[t.fog.notna()].copy()
        t["support"]=support;t["fold"]=fold
        preds.append(t[["support","fold","station","utc","year","region","eligible","fog",*variants]])
p=pd.concat(preds,ignore_index=True)
keys=["support","station","utc","year","region","eligible","fog"]
assert (p.groupby(keys).size()==4).all()
ensemble=p.groupby(keys,as_index=False)[variants].mean();ensemble["fold"]="ensemble"
p=pd.concat([p,ensemble],ignore_index=True)
# The all-fold ensemble is primary; individual folds are sensitivity, not selected by metrics.
rows=[];ss=[]
for (support,fold,year,region,station),t in p.groupby(["support","fold","year","region","station"]):
    d=dict(support=support,fold=fold,year=year,region=region,station=station,n=len(t),events=t.fog.sum(),eligible=t.eligible.iloc[0],obs=t.fog.mean())
    for v in variants:
        d[v]=t[v].mean()
        d[v+"_AP"]=ap(t.fog,t[v]) if t.fog.nunique()==2 else np.nan
        d[v+"_AUC"]=auc(t.fog,t[v]) if t.fog.nunique()==2 else np.nan
    ss.append(d)
ss=pd.DataFrame(ss);ss.to_csv(out/"sites.csv",index=False)
def corr(t,v):
    return t.obs.corr(t[v],method="spearman") if t.obs.nunique()>1 and t[v].nunique()>1 else np.nan
def macro(t,v):
    values=[corr(q,v) for _,q in t.groupby("region")]
    return np.nanmean(values) if np.isfinite(values).any() else np.nan
ci=[];rng=np.random.default_rng(20261223)
for (support,fold,year),z in p.groupby(["support","fold","year"]):
    a0=ss[(ss.support==support)&(ss.fold==fold)&(ss.year==year)]
    for group,t in [("all",z),("eligible",z[z.eligible]),("other",z[~z.eligible]),*z.groupby("region")]:
        if not len(t):continue
        a=a0[a0.station.isin(t.station.unique())].reset_index(drop=True)
        for v in variants:
            rows.append(dict(support=support,fold=fold,year=year,group=group,variant=v,n=len(t),stations=len(a),events=t.fog.sum(),AP=ap(t.fog,t[v]) if t.fog.nunique()==2 else np.nan,AUC=auc(t.fog,t[v]) if t.fog.nunique()==2 else np.nan,site_AP=a[v+"_AP"].mean(),site_AUC=a[v+"_AUC"].mean(),rho=corr(a,v),macro_rho=macro(a,v),MAE=100*abs(a.obs-a[v]).mean(),bias=100*(a[v]-a.obs).mean()))
        if fold!="ensemble" or support!="observed" or group not in ["all","eligible"]:continue
        if t.fog.nunique()<2:continue
        # Paired spatially stratified station bootstrap, no test-label fitting.
        ids={k:i for i,k in enumerate(a.station)}
        groups={k:g for k,g in t.groupby("station")}
        indices={k:g.index.to_numpy() for k,g in groups.items()}
        strata=[q.station.to_numpy() for _,q in a.groupby("region")]
        y=p.fog.to_numpy();vv={v:p[v].to_numpy() for v in variants}
        pairs=[("contrast","recal_raw"),("both_exact","recal_raw"),("joint_exact","recal_raw"),("both_geom","recal_raw"),("joint_geom","recal_raw"),("timing_only","raw")]
        db={k:[] for k in pairs}
        for _ in range(200):
            sample=np.concatenate([rng.choice(q,len(q),replace=True) for q in strata])
            idx=np.concatenate([indices[k] for k in sample]);u=a.iloc[[ids[k] for k in sample]]
            if len(np.unique(y[idx]))<2:continue
            aps={v:ap(y[idx],vv[v][idx]) for v in set(k for pair in pairs for k in pair)}
            for v,b in pairs:
                db[v,b].append([aps[v]-aps[b],macro(u,v)-macro(u,b),100*(abs(u.obs-u[v])-abs(u.obs-u[b])).mean()])
        for (v,b),vals in db.items():
            for j,m in enumerate(["AP","macro_rho","MAE"]):
                a1=np.asarray(vals)[:,j];a1=a1[np.isfinite(a1)]
                ci.append(dict(year=year,group=group,variant=v,comparison=b,metric=m,lower=np.quantile(a1,.025) if len(a1) else np.nan,upper=np.quantile(a1,.975) if len(a1) else np.nan,valid=len(a1)))
pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)
pd.DataFrame(ci).to_csv(out/"intervals.csv",index=False)
ensemble.to_csv(out/"predictions.csv.gz",index=False)
print(pd.DataFrame(rows).query("fold=='ensemble' and group=='all'").to_string(index=False))
