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

# All four Japanese geographic-block models predict every Mekong station.
# Average fixed fold-specific probabilities AFTER fixed frequency calibration.
folds=["central","north","northeast","southwest"]
variants=["raw","recal_raw","contrast"]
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
            btarget=expit(base.intercept+base.raw_slope*lr)
            ctarget=expit(contrast.intercept+contrast.raw_slope*lr+contrast.contrast*dc)
            for key,p,target in [("recal_raw",r,btarget),("contrast",r,ctarget)]:
                t.loc[q.index,key]=reconcile(p,target)
        t=t[t.fog.notna()].copy()
        t["support"]=support;t["fold"]=fold
        preds.append(t[["support","fold","station","utc","year","region","eligible","fog",*variants]])
p=pd.concat(preds,ignore_index=True)
keys=["support","station","utc","year","region","eligible","fog"]
assert (p.groupby(keys).size()==4).all()
ensemble=p.groupby(keys,as_index=False)[variants].mean();ensemble["fold"]="ensemble"

transport=pd.read_csv("out/transport.csv.gz",parse_dates=["utc"])
d=ensemble.merge(transport[["station","utc","horizontal","lee"]],on=["station","utc"],validate="m:1")
assert len(d)==len(ensemble)==2*obs.fog.notna().sum()
from scipy.stats import rankdata
from scipy.optimize import brentq
d=d[d.support=="observed"].reset_index(drop=True)
assert len(d)==93806 and d.fog.sum()==430
assert not d.duplicated(["station","utc"]).any() and len(sites)==d.station.nunique()
models=["horizontal","contrast","hybrid","half"]
for (yr,site),t in d.groupby(["year","station"]):
    p=t.horizontal.to_numpy()
    assert np.all((p>0)&(p<1))
    z=logit(p)
    for k,w in [("hybrid",1.),("half",.5)]:
        target=(1-w)*p.mean()+w*t.contrast.mean()
        shift=brentq(lambda a: expit(z+a).mean()-target,-100,100,xtol=1e-13)
        q=expit(z+shift)
        assert abs(q.mean()-target)<1e-12
        assert np.array_equal(rankdata(q),rankdata(p))
        if t.fog.sum():assert abs(ap(t.fog,q)-ap(t.fog,p))<1e-12
        d.loc[t.index,k]=q
d.to_csv(out/"predictions.csv.gz",index=False)
rng=np.random.default_rng(20261224)
scores=[];intervals=[];B=2000
regions=[]
def rank_corr(a,b):
    x=rankdata(a,axis=1); y=rankdata(b,axis=1)
    x-=x.mean(1,keepdims=True); y-=y.mean(1,keepdims=True)
    with np.errstate(invalid="ignore"):
        return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
for yr in [2021,2024]:
    primary=d[(d.year==yr)&(d.support=="observed")]
    for group,t in [("observed",primary)]:
        st=t.groupby(["region","station"])[["fog"]+models].mean().reset_index()
        for region,h in t.groupby("region"):
            ss=st[st.region==region]
            for k in models:
                regions.append([yr,group,region,len(ss),len(h),h.fog.sum(),k,ap(h.fog,h[k]),ss.fog.corr(ss[k],method="spearman")])
        ix=st.set_index("station").index.get_indexer(t.station)
        draws=[]
        for reg,h in st.groupby("region"):
            u=h.index.to_numpy()
            draws.append(np.vstack([u,rng.choice(u,(B,len(u)))]))
        ids=np.hstack(draws)
        weights=np.array([np.bincount(row,minlength=len(st)) for row in ids])
        vals={}
        for k in models:
            obs=st.fog.to_numpy(); pred=st[k].to_numpy()
            mae=100*np.abs(pred-obs)[ids].mean(1)
            rho=np.nanmean([rank_corr(obs[z],pred[z]) for z in draws if z.shape[1]>=3],axis=0)
            # Compress tied scores and count all preceding observations at event thresholds.
            prob=t[k].to_numpy(); event=t.fog.to_numpy()==1
            thresholds=-np.unique(-prob[event])
            bins=np.searchsorted(-thresholds,-prob,side="left")
            def counts(mask):
                mat=np.zeros((len(st),len(thresholds)+1))
                np.add.at(mat,(ix[mask],bins[mask]),1)
                return weights@mat[:,:-1]
            hit=counts(event);tot=counts(np.ones(len(t),bool)).cumsum(1)
            precision=hit.cumsum(1)/np.maximum(tot,1)
            AP=(hit*precision).sum(1)/hit.sum(1)
            assert np.isclose(AP[0],ap(event,prob))
            vals[k]=np.column_stack([AP,rho,mae])
            scores.append([yr,group,k,len(st),event.sum(),*vals[k][0]])
        assert np.allclose(vals["hybrid"][:,1:],vals["contrast"][:,1:],atol=1e-10,equal_nan=True)
        for k,base in [("hybrid","horizontal"),("hybrid","contrast"),("half","horizontal")]:
            for metric,v in zip(["AP","macro_rho","mae_pp"],(vals[k]-vals[base]).T):
                intervals.append([yr,group,k,base,metric,v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
            v=vals[k][:,0]/vals[base][:,0]
            intervals.append([yr,group,k,base,"AP_ratio",v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
for name,data,cols in [("scores",scores,"year group model stations events AP macro_rho mae_pp"),("intervals",intervals,"year group model reference metric delta lo hi valid")]:
    df=pd.DataFrame(data,columns=cols.split())
    df.to_csv(out/(name+".csv"),index=False)
    print(df[df.group=="observed"].to_string(index=False))
pd.DataFrame(regions,columns="year support region sites reports events model AP rho".split()).to_csv(out/"regions.csv",index=False)

loo=[]
for yr,t in d[d.support=="observed"].groupby("year"):
    for site in sorted(t.station.unique()):
        h=t[t.station!=site]
        ss=h.groupby(["station","region"])[["fog"]+models].mean().reset_index()
        for m in models:
            rho=np.nanmean([s.fog.corr(s[m],method="spearman") for _,s in ss.groupby("region") if len(s)>=3])
            loo.append([yr,site,m,ap(h.fog,h[m]),rho,100*(ss.fog-ss[m]).abs().mean()])
pd.DataFrame(loo,columns="year excluded model AP rho mae_pp".split()).to_csv(out/"loo.csv",index=False)

within=[]
for (year,station),h in d[d.support=="observed"].groupby(["year","station"]):
    row=dict(year=year,station=station,region=h.region.iloc[0],n=len(h),events=h.fog.sum(),obs=h.fog.mean(),eligible=h.eligible.iloc[0])
    for m in models:
        row[m]=h[m].mean()
        row[m+"_AP"]=ap(h.fog,h[m]) if h.fog.sum()>0 else np.nan
    within.append(row)
pd.DataFrame(within).merge(sites,on=["station","region"]).to_csv(out/"sites.csv",index=False)

l=pd.read_csv(out/"loo.csv")
for yr,h in l.groupby("year"):
    for key in ["AP","rho","mae_pp"]:
        z=h.pivot(index="excluded",columns="model",values=key)
        diff=z.half-z.horizontal
        print(yr,key,"LOO",diff.min(),diff.max(),(diff>0).sum())
print(pd.read_csv(out/"sites.csv").groupby("year")[["horizontal_AP","half_AP"]].mean())


hours=[]
for (year,hour),h in d.groupby(["year",d.utc.dt.hour]):
    for k in ["horizontal","half"]:
        hours.append([year,hour,len(h),h.fog.sum(),k,ap(h.fog,h[k]) if h.fog.sum() else np.nan])
pd.DataFrame(hours,columns="year UTC reports events model AP".split()).to_csv(out/"hours.csv",index=False)
