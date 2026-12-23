from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc,brier_score_loss
out=Path("out");out.mkdir(exist_ok=True)
o=pd.read_csv("prior/heldout.csv.gz",usecols=["station","utc","fog","VIS","LATITUDE","LONGITUDE","recal","inflow_only"])
o["station"]="o"+o.station.astype(str);o["utc"]=pd.to_datetime(o.utc,format="mixed")
o["lowvis"]=(pd.to_numeric(o.VIS.str.split(",").str[0],errors="coerce")<1000).astype(int)
assert len(o)==93881 and o.fog.sum()==314 and o.station.nunique()==65
n=pd.read_csv("stations/new_obs.csv.gz");n["utc"]=pd.to_datetime(n.utc,format="mixed")
sites=pd.read_csv("stations/new_sites.csv")
n=n.merge(sites,on="station",validate="m:1")
files=sorted(Path("weather").glob("weather*.csv.gz"));assert len(files)==48
w=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);w["utc"]=pd.to_datetime(w.utc,format="mixed")
assert not w.duplicated(["station","utc"]).any()
n0=len(n);o=o.merge(w,on=["station","utc"],validate="1:1");n=n.merge(w,on=["station","utc"],validate="1:1")
# Rounded observations around year boundary are explicitly reported.
assert len(o)==93881 and len(n)>=n0-2*sites.station.nunique()
def geo(z):
    return np.select([z.LATITUDE>=41.3,z.LATITUDE>=37,z.LONGITUDE>=135],["north","northeast","central"],default="southwest")
o["region"]=geo(o);assert (n.region==geo(n)).all()
print("new",len(n),"stations",n.station.nunique(),"fog",n.fog.sum(),"missing",n.fog.isna().sum(),flush=True)
for z in [o,n]:
    z["hour"]=(z.utc.dt.hour==6).astype(int)
    z["sin"]=np.sin(2*np.pi*z.utc.dt.dayofyear/365.25);z["cos"]=np.cos(2*np.pi*z.utc.dt.dayofyear/365.25)
    for f in ["deficit","dawn","dry_rate"]:z["log_"+f]=np.log1p(z[f].clip(lower=0))
    z["RH90"]=np.maximum(0,z.RH-90)
    z["rh_dry"]=np.maximum(0,90-z.RH)
    z["cell"]=np.round(z.LATITUDE*4).astype(int).astype(str)+":"+np.round(z.LONGITUDE*4).astype(int).astype(str)
n["grid_separate"]=~n.cell.isin(o.cell)
base=["RH90","rh_dry","log_deficit","hour","sin","cos"]
models={"rh_only":["RH90","rh_dry"],"current":base,"dawn":base+["log_dawn"],"persist":base+["log_dawn","sat_fraction"],"dry":base+["log_dawn","log_dry_rate"],"full":base+["log_dawn","sat_fraction","log_dry_rate"]}
# No labels from the new panel enter any fit or scaler; fixed regularization.
rows=[];coeff=[]
def predict(g,t,lab,m,prefix,reg):
    cols=models[m];u=g.dropna(subset=[lab]);y=u[lab].astype(int)
    assert y.nunique()==2
    ss=StandardScaler().fit(u[cols])
    lr=LogisticRegression(C=1,max_iter=1000).fit(ss.transform(u[cols]),y)
    t=t.copy();t[prefix+m]=lr.predict_proba(ss.transform(t[cols]))[:,1]
    for f,mu,sd,b in zip(cols,ss.mean_,ss.scale_,lr.coef_[0]):coeff.append([lab,prefix,reg,m,f,mu,sd,b,lr.intercept_[0],len(u),int(y.sum())])
    return t[prefix+m].values
for lab in ["fog","lowvis"]:
    for m in models:
        n[lab+"_ext_"+m]=predict(o,n,lab,m,lab+"_ext_","all")
        for reg,t in n.groupby("region"):
            n.loc[t.index,lab+"_blocked_"+m]=predict(o[o.region!=reg],t,lab,m,lab+"_blocked_",reg)
def score(t,lab,col):
    t=t.dropna(subset=[lab]);y=t[lab];p=t[col]
    s=t.groupby("station")[[lab,col]].mean()
    ok=y.nunique()==2
    return [len(t),len(s),int(y.sum()),ap(y,p) if ok else np.nan,auc(y,p) if ok else np.nan,s[lab].corr(s[col],method="spearman"),100*(s[lab]-s[col]).abs().mean(),100*(p.mean()-y.mean()),brier_score_loss(y,p)]
sub=[("all",n),("grid_separate",n[n.grid_separate]),("no_north",n[n.region!="north"]),*n.groupby("region")]
for name,t in sub:
    if not len(t):continue
    for lab in ["fog","lowvis"]:
        for split in ["ext","blocked"]:
            for m in models:
                rows.append([name,lab,split,m,*score(t,lab,lab+"_"+split+"_"+m)])
scores=pd.DataFrame(rows,columns="region outcome split model n stations fog AP AUC rho mae bias brier".split())
scores.to_csv(out/"scores.csv",index=False)
scores[scores.region.isin(n.region.unique())].groupby(["outcome","split","model"])[["AP","AUC","rho","mae","bias"]].mean().to_csv(out/"macro.csv")
pd.DataFrame(coeff,columns="outcome split region model feature mean sd coef intercept train_n positives".split()).to_csv(out/"coefficients.csv",index=False)
for lab in ["fog","lowvis"]:
    n[lab+"_valid"]=n[lab].notna()
cols=[f"fog_{s}_{m}" for s in ["ext","blocked"] for m in models]
ns=n.dropna(subset=["fog"]).groupby("station")[["fog",*cols]].mean().reset_index().merge(sites,on="station")
ns.to_csv(out/"site_scores.csv",index=False)
rng=np.random.default_rng(20261223);ci=[]
for name,t in sub:
    if name not in ["all","grid_separate","no_north"] or not len(t):continue
    t=t.dropna(subset=["fog"])
    ids=[v.index.values for _,v in t.groupby("station")]
    ya=n.fog.to_numpy()
    for split in ["ext","blocked"]:
        cols=[f"fog_{split}_{m}" for m in ["current","dawn","full"]]
        p=n[cols].to_numpy();fs=t.groupby("station")[["fog",*cols]].mean().to_numpy()
        vals=[]
        for i in range(300):
            a=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in a])
            if len(np.unique(ya[j]))<2:continue
            av=[ap(ya[j],p[j,k]) for k in range(3)];r=[spearmanr(fs[a,0],fs[a,k]).statistic for k in range(1,4)]
            vals.append([av[2]-av[0],av[2]-av[1],r[2]-r[0],r[2]-r[1]])
        for m,v in zip(["AP_vs_current","AP_vs_dawn","rho_vs_current","rho_vs_dawn"],np.array(vals).T):
            ci.append([name,split,m,np.nanquantile(v,.025),np.nanquantile(v,.975),np.isfinite(v).sum()])
pd.DataFrame(ci,columns=["region","split","metric","lo","hi","valid"]).to_csv(out/"intervals.csv",index=False)
n.to_csv(out/"external_predictions.csv.gz",index=False)
print(scores[(scores.region=="all")&(scores.outcome=="fog")].to_string(index=False))
