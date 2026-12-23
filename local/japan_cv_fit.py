from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,brier_score_loss
out=Path("out");out.mkdir(exist_ok=True)
sites=pd.read_csv("stations/new_sites.csv")
n=pd.concat([pd.read_csv("obs22/obs2022.csv.gz"),pd.read_csv("obs24/obs2024.csv.gz"),pd.read_csv("obs25/obs2025.csv.gz")],ignore_index=True)
n["utc"]=pd.to_datetime(n.utc,format="mixed");n=n.merge(sites,on="station",validate="m:1");n["year"]=n.utc.dt.year
assert set(n.year)=={2022,2024,2025}
files=sorted(Path("weather").glob("weather*.csv.gz"));assert len(files)==60
w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);w["utc"]=pd.to_datetime(w.utc,format="mixed")
assert not w.duplicated(["station","utc"]).any()
n0=len(n);n=n.merge(w,on=["station","utc"],validate="1:1").merge(pd.read_csv("terrain/terrain.csv"),on="station",validate="m:1");assert len(n)==n0
n["hour"]=(n.utc.dt.hour==6).astype(int);n["sin"]=np.sin(2*np.pi*n.utc.dt.dayofyear/365.25);n["cos"]=np.cos(2*np.pi*n.utc.dt.dayofyear/365.25)
c=pd.read_csv("prior/coefficients.csv")
variants=["raw","basin15","nested15","budget","heat_only","no_local_rad","half_inflow"]
def feature(t,v):
    x=pd.DataFrame(index=t.index)
    x["RH90"]=np.maximum(0,t[v+"_RH"]-90);x["rh_dry"]=np.maximum(0,90-t[v+"_RH"])
    x["log_deficit"]=np.log1p(t[v+"_deficit"].clip(lower=0))
    for f in ["hour","sin","cos"]:x[f]=t[f]
    x["log_dawn"]=np.log1p(t[v+"_dawn"].clip(lower=0))
    x["sat_fraction"]=t[v+"_sat_fraction"]
    x["log_dry_rate"]=np.log1p(t[v+"_dry_rate"].clip(lower=0))
    return x
for lab in ["fog","lowvis"]:
    for m in ["full","dawn"]:
        for split,subs in [("ext",[("all",n)]),("blocked",list(n.groupby("region")))]:
            for reg,t in subs:
                cc=c[(c.outcome==lab)&(c.split==lab+"_"+split+"_")&(c.region==reg)&(c.model==m)]
                assert len(cc)>0
                for v in variants:
                    X=feature(t,v)[cc.feature.tolist()].values
                    pred=expit(((X-cc["mean"].values)/cc.sd.values)@cc.coef.values+cc.intercept.iloc[0])
                    n.loc[t.index,f"{lab}_{split}_{m}_{v}"]=pred
old=pd.read_csv("prior_multi/predictions.csv.gz");old=old[old.year==2024].copy();old["utc"]=pd.to_datetime(old.utc,format="mixed")
check=n[n.year==2024].merge(old,on=["station","utc"],suffixes=("","_old"),validate="1:1")
assert len(check)==len(old)==len(n[n.year==2024])
for v in ["raw","nested15","basin15"]:
    col="fog_blocked_full_"+v
    assert np.max(np.abs(check[col]-check[col+"_old"]))<1e-5,v
n=n.merge(pd.read_csv("cv/cv_geometry.csv"),on="station",validate="m:1")
n["basin_class"]=np.where(n.area>0,"enclosed","other")
def metrics(t,lab,col):
    t=t.dropna(subset=[lab]);y=t[lab];p=t[col];s=t.groupby("station")[[lab,col]].mean()
    ok=y.nunique()==2
    return [len(t),len(s),int(y.sum()),ap(y,p) if ok else np.nan,auc(y,p) if ok else np.nan,s[lab].corr(s[col],method="spearman"),100*(s[lab]-s[col]).abs().mean(),100*(p.mean()-y.mean()),brier_score_loss(y,p)]
rows=[];ci=[];ds=[];sites=[]
rng=np.random.default_rng(20261223)
for yr,z in n.groupby("year"):
    subs=[("all",z),("no_north",z[z.region!="north"]),*z.groupby("region"),*z.groupby("basin_class")]
    for reg,t in subs:
        for lab in ["fog","lowvis"]:
            for split in ["ext","blocked"]:
                for m in ["full","dawn"]:
                    for v in variants:rows.append([yr,reg,lab,split,m,v,*metrics(t,lab,f"{lab}_{split}_{m}_{v}")])
        for lab,g in [("all",t),("fog",t[t.fog==1]),("nonfog",t[t.fog==0])]:
            if len(g):
                for v in variants[1:]:
                    ds.append([yr,reg,lab,v,len(g),g.station.nunique(),g.basin15.mean(),g.local_gate.mean(),(g[v+"_dawn"]-g.raw_dawn).mean(),(g[v+"_sat_fraction"]-g.raw_sat_fraction).mean(),((g[v+"_sat_fraction"]-g.raw_sat_fraction).abs()>1e-6).mean()])
        if reg not in ["all","no_north","enclosed"] and reg not in n.region.unique():continue
        t=t.dropna(subset=["fog"])
        if t.station.nunique()<2 or t.fog.sum()==0:continue
        ids=[v.index.values for _,v in t.groupby("station")];y=n.fog.to_numpy()
        cols=["fog_blocked_full_raw","fog_blocked_full_budget","fog_blocked_full_nested15"]
        pp=n[cols].to_numpy();fs=t.groupby("station")[["fog",*cols]].mean().to_numpy()
        vals=[]
        for i in range(300):
            a=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in a])
            if len(np.unique(y[j]))<2:continue
            av=[ap(y[j],pp[j,k]) for k in range(3)];rr=[spearmanr(fs[a,0],fs[a,k]).statistic for k in range(1,4)]
            vals.append([av[1]-av[0],av[2]-av[0],rr[1]-rr[0],rr[2]-rr[0],av[1]-av[2],rr[1]-rr[2]])
        if len(vals):
            for m,v in zip(["budget_AP_vs_raw","nested_AP_vs_raw","budget_rho_vs_raw","nested_rho_vs_raw","budget_AP_vs_nested","budget_rho_vs_nested"],np.array(vals).T):
                ok=v[np.isfinite(v)];ci.append([yr,reg,m,np.quantile(ok,.025) if len(ok) else np.nan,np.quantile(ok,.975) if len(ok) else np.nan,len(ok)])
    for st,t in z.dropna(subset=["fog"]).groupby("station"):
        sites.append([yr,st,t.NAME.iloc[0],t.region.iloc[0],len(t),t.fog.sum(),t.fog.mean(),t.basin15.iloc[0],t.local_gate.iloc[0],*[t[f"fog_blocked_full_{v}"].mean() for v in variants]])
scores=pd.DataFrame(rows,columns="year region outcome split model variant n stations fog AP AUC rho mae bias brier".split())
scores.to_csv(out/"scores.csv",index=False)
scores[scores.region.isin(n.region.unique())].groupby(["year","outcome","split","model","variant"])[["AP","AUC","rho","mae","bias"]].mean().to_csv(out/"macro.csv")
pd.DataFrame(ci,columns=["year","region","metric","lo","hi","valid"]).to_csv(out/"intervals.csv",index=False)
pd.DataFrame(ds,columns="year region label variant n stations basin15 local_gate dawn_delta sat_delta changed".split()).to_csv(out/"diagnostics.csv",index=False)
pd.DataFrame(sites,columns=["year","station","name","region","n","fog","obs","basin15","local_gate",*variants]).to_csv(out/"sites.csv",index=False)
n[["station","utc","year","region","fog","lowvis","basin15","local_gate","liquid_gkg","max_liquid_gkg","area","volume",*[f"fog_blocked_full_{v}" for v in variants]]].to_csv(out/"predictions.csv.gz",index=False)
print(scores[(scores.region=="all")&(scores.outcome=="fog")&(scores.split=="blocked")&(scores.model=="full")].to_string(index=False))

n.groupby(["year","region","fog"])[["liquid_gkg","max_liquid_gkg","area"]].agg(["mean","median","count"]).to_csv(out/"liquid_diagnostics.csv")
# Direct diagnostic: only eligible valleys; liquid is a proxy and not a calibrated visibility estimate.
rows=[]
for yr,z in n[(n.area>0)&n.fog.notna()].groupby("year"):
    rows.append([yr,len(z),z.station.nunique(),z.fog.sum(),ap(z.fog,z.liquid_gkg) if z.fog.nunique()==2 else np.nan,auc(z.fog,z.liquid_gkg) if z.fog.nunique()==2 else np.nan])
pd.DataFrame(rows,columns=["year","n","stations","events","liquid_AP","liquid_AUC"]).to_csv(out/"liquid_scores.csv",index=False)
