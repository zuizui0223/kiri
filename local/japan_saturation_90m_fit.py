from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,brier_score_loss
out=Path("out");out.mkdir(exist_ok=True)
n=pd.read_csv("prior/external_predictions.csv.gz");n["utc"]=pd.to_datetime(n.utc,format="mixed")
assert len(n)==94815 and n.fog.sum()==212 and n.station.nunique()==147
files=sorted(Path("weather").glob("weather*.csv.gz"));assert len(files)==48
w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);w["utc"]=pd.to_datetime(w.utc,format="mixed")
assert not w.duplicated(["station","utc"]).any()
n=n.merge(w,on=["station","utc"],validate="1:1").merge(pd.read_csv("terrain/terrain.csv"),on="station",validate="m:1")
assert len(n)==94815 and n.fog.sum()==212
features=["RH","deficit","dawn","sat_fraction","dry_rate"]
for f in features:
    delta=np.max(np.abs(n[f]-n["raw_"+f]));print(f,delta)
    assert delta<1e-4,(f,delta)
c=pd.read_csv("prior/coefficients.csv")
variants=["raw","pool1","pool2","pool4","elev","combined","history2"]
def feature(t,v):
    # History-only isolates prior-night correction while retaining current humidity.
    q="pool2" if v=="history2" else v
    u="raw" if v=="history2" else v
    x=pd.DataFrame(index=t.index)
    x["RH90"]=np.maximum(0,t[u+"_RH"]-90);x["rh_dry"]=np.maximum(0,90-t[u+"_RH"])
    x["log_deficit"]=np.log1p(t[u+"_deficit"].clip(lower=0))
    for f in ["hour","sin","cos"]:x[f]=t[f]
    x["log_dawn"]=np.log1p(t[q+"_dawn"].clip(lower=0))
    x["sat_fraction"]=t[q+"_sat_fraction"]
    x["log_dry_rate"]=np.log1p(t[q+"_dry_rate"].clip(lower=0))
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
                    if v=="raw":assert np.max(np.abs(pred-t[f"{lab}_{split}_{m}"]))<1e-5
                    n.loc[t.index,f"{lab}_{split}_{m}_{v}"]=pred
# Terrain subclasses fixed by signed DEM relative to 2 km median.
n["terrain_class"]=np.select([n.tpi<=-10,n.tpi>=10],["valley","ridge"],default="flat")
n["elev_relief"]=(n.delta_z.abs()>=100)
def metrics(t,lab,col):
    t=t.dropna(subset=[lab]);y=t[lab];p=t[col];s=t.groupby("station")[[lab,col]].mean()
    ok=y.nunique()==2
    return [len(t),len(s),int(y.sum()),ap(y,p) if ok else np.nan,auc(y,p) if ok else np.nan,s[lab].corr(s[col],method="spearman"),100*(s[lab]-s[col]).abs().mean(),100*(p.mean()-y.mean()),brier_score_loss(y,p)]
sub=[("all",n),("no_north",n[n.region!="north"]),("relief",n[n.elev_relief]),("tpi_nonflat",n[n.terrain_class!="flat"]),*n.groupby("region"),*n.groupby("terrain_class")]
rows=[]
for reg,t in sub:
    if len(t)==0:continue
    for lab in ["fog","lowvis"]:
        for split in ["ext","blocked"]:
            for m in ["full","dawn"]:
                for v in variants:
                    rows.append([reg,lab,split,m,v,*metrics(t,lab,f"{lab}_{split}_{m}_{v}")])
scores=pd.DataFrame(rows,columns="region outcome split model variant n stations fog AP AUC rho mae bias brier".split())
scores.to_csv(out/"scores.csv",index=False)
scores[scores.region.isin(n.region.unique())].groupby(["outcome","split","model","variant"])[["AP","AUC","rho","mae","bias"]].mean().to_csv(out/"macro.csv")
cs=[f"fog_blocked_{m}_{v}" for m in ["full","dawn"] for v in variants]
site=n.dropna(subset=["fog"]).groupby("station")[["fog",*cs]].mean().reset_index().merge(n[["station","NAME","region","tpi","delta_z","terrain_class","dem_metadata_delta"]].drop_duplicates("station"),on="station")
site.to_csv(out/"sites.csv",index=False)
# Primary comparisons: frozen full pool2 vs raw. Separate static elevation sensitivity.
rng=np.random.default_rng(20261223);ci=[]
for reg,t in sub:
    if reg not in ["all","no_north","tpi_nonflat"] and reg not in n.region.unique():continue
    t=t.dropna(subset=["fog"])
    if t.station.nunique()<2 or t.fog.sum()==0:continue
    ids=[v.index.values for _,v in t.groupby("station")];y=n.fog.to_numpy()
    cols=["fog_blocked_full_raw","fog_blocked_full_pool2","fog_blocked_full_combined"]
    p=n[cols].to_numpy();fs=t.groupby("station")[["fog",*cols]].mean().to_numpy()
    vals=[]
    for i in range(300):
        a=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in a])
        if len(np.unique(y[j]))<2:continue
        av=[ap(y[j],p[j,k]) for k in range(3)];rr=[spearmanr(fs[a,0],fs[a,k]).statistic for k in range(1,4)]
        vals.append([av[1]-av[0],av[2]-av[0],rr[1]-rr[0],rr[2]-rr[0]])
    if len(vals)==0:continue
    for m,v in zip(["pool_AP","combined_AP","pool_rho","combined_rho"],np.array(vals).T):
        ok=v[np.isfinite(v)]
        ci.append([reg,m,np.quantile(ok,.025) if len(ok) else np.nan,np.quantile(ok,.975) if len(ok) else np.nan,len(ok)])
pd.DataFrame(ci,columns=["region","metric","lo","hi","valid"]).to_csv(out/"intervals.csv",index=False)
d=[]
for reg,t in sub:
    for lab,g in [("all",t),("fog",t[t.fog==1]),("nonfog",t[t.fog==0])]:
        for v in variants[1:6]:
            if len(g):d.append([reg,lab,v,len(g),g.station.nunique(),g.tpi.mean(),g.delta_z.mean(),(g[v+"_dawn"]-g.raw_dawn).mean(),(g[v+"_sat_fraction"]-g.raw_sat_fraction).mean(),((g[v+"_sat_fraction"]-g.raw_sat_fraction).abs()>1e-6).mean()])
pd.DataFrame(d,columns="region label variant n stations tpi delta_z dawn_delta sat_fraction_delta fraction_changed".split()).to_csv(out/"diagnostics.csv",index=False)
n[["station","utc","region","fog","terrain_class","tpi","delta_z","wind00",*cs,*[f"{v}_{f}" for v in variants[:6] for f in features]]].to_csv(out/"predictions.csv.gz",index=False)
print(scores[(scores.region=="all")&(scores.outcome=="fog")&(scores.split=="blocked")].to_string(index=False))
