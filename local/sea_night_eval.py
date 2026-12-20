from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
def read(path):
    d=pd.read_csv(path)
    d["utc"]=pd.to_datetime(d.utc,format="mixed")
    return d
old=read("prior/heldout.csv.gz")
files=sorted(Path("inputs").glob("inputs*.csv.gz"))
assert len(files)==36
x=pd.concat([read(p) for p in files])
z=old.merge(x,on=["station","utc"],validate="1:1")
assert len(z)==len(old)==93881
z["sea"]=expit((z.raw-90)/4)*(1-np.exp(-z.fetch_km/30))*expit(z.dew_minus_sst/1.5)*np.exp(-z.dem.clip(lower=0)/250)
z["cold"]=z.valley*(1-np.exp(-z.cooling.clip(lower=0)/2))*z.inv_hours/12
models={"sea_only":["sea"],"cold_only":["cold"],"new":["sea","cold","mountain"]}
shares=[]
for region,t in z.groupby("region"):
    g=z[z.region!=region]
    for name,cols in models.items():
        def features(a):return a[["lee",*cols]].values
        X=features(g);y=g.fog.to_numpy()
        prior=np.log([1]+[.01]*len(cols))
        def objective(theta):
            coef=np.exp(theta)
            h=X@coef
            p=-np.expm1(-h)
            return ((1-y)*h-y*np.log(p)).sum()+.5*np.sum((theta-prior)**2),(X.T@(1-y/p))*coef+theta-prior
        fit=minimize(objective,prior,jac=True,method="L-BFGS-B",bounds=[(-16,5)]*len(prior))
        assert fit.success,fit.message
        terms=features(t)*np.exp(fit.x)
        h=terms.sum(axis=1);p=-np.expm1(-h)
        z.loc[t.index,name]=p
        if name=="new":shares.append([region,*((terms/h[:,None]*p[:,None]).sum(0)/p.sum()*100)])
rows=[];sites=[]
for reg,g in [("all",z),*z.groupby("region")]:
    for name in ["lee","recal","mechanisms",*models]:
        f=g.groupby("station")[["fog",name]].mean()
        rows.append([reg,name,len(g),len(f),g.fog.sum(),ap(g.fog,g[name]),auc(g.fog,g[name]),f.fog.corr(f[name],method="spearman"),100*(f.fog-f[name]).abs().mean()])
        if reg!="all":
            for st,(obs,p) in f.iterrows():sites.append([reg,name,st,obs,p])
pd.DataFrame(rows,columns="region model n stations fog AP AUC rho mae".split()).to_csv(out/"scores.csv",index=False)
pd.DataFrame(sites,columns="region model station obs predicted".split()).to_csv(out/"sites.csv",index=False)
pd.DataFrame(shares,columns="region background marine valley mountain".split()).to_csv(out/"shares.csv",index=False)
z.to_csv(out/"heldout.csv.gz",index=False)
