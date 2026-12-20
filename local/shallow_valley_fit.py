from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
def read(p):
    d=pd.read_csv(p)
    d["utc"]=pd.to_datetime(d.utc,format="mixed")
    return d
old=read("prior/heldout.csv.gz")
files=sorted(Path("inputs").glob("shallow*.csv.gz"))
assert len(files)==36
z=old.merge(pd.concat([read(p) for p in files]),on=["station","utc"],validate="1:1")
assert len(z)==len(old)==93881 and z.fog.sum()==314
@lru_cache(None)
def tile(i,j):
    p=Path(f"frozen/tile{i}_{j}.npz")
    if not p.exists():return None
    with np.load(p) as f:return f["data"],f["inv"].ravel()
def elev(x,y):
    a=np.full(x.shape,np.nan)
    for key in np.unique(np.floor(y).astype(int)*1000+np.floor(x).astype(int)):
        i,j=divmod(int(key),1000)
        sel=(np.floor(y)==i)&(np.floor(x)==j)
        t=tile(i,j)
        if t is None:continue
        data,inv=t
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=data[np.clip(np.floor(row).astype(int),0,data.shape[0]-1),np.clip(np.floor(col).astype(int),0,data.shape[1]-1)]
    return a
static=[]
# Equal-angle rings with approximately 90 m radial separation locally;
# outer ring sampled uniformly by 90 m square grid.
for station,g in z.groupby("station"):
    r=g.iloc[0]; x,y,h=r.LONGITUDE,r.LATITUDE,r.dem
    v=np.arange(-4950,4951,90)
    X,Y=np.meshgrid(v,v); D=np.hypot(X,Y)
    sel=(D<=5000)&(D>=180); X,Y,D=X[sel],Y[sel],D[sel]
    a=elev(x+X/(111320*np.cos(np.radians(y))),y+Y/111320)
    inner=D<=1000; outer=(D>1000)
    valid=np.isfinite(a)&(a>-500)
    assert valid[inner].mean()>=.95 and valid[outer].mean()>=.95,(station,valid.mean())
    # Depression relative to surrounding terrain at 1 km and 1-5 km.
    d1=np.mean(a[valid&inner])-h;d5=np.mean(a[valid&outer])-h
    frac=np.mean(a[valid&outer]>h+10)
    pond=(1-np.exp(-max(d1,0)/20))*(.5+.5*(1-np.exp(-max(d5,0)/100)))*frac
    static.append([station,h,d1,d5,frac,pond,valid.mean()])
static=pd.DataFrame(static,columns="station dem90 depression1km depression5km higher_fraction pond dem_coverage".split())
static.to_csv(out/"terrain.csv",index=False)
z=z.merge(static,on="station",validate="m:1")
wet=expit((z.raw-90)/4)
cool=1-np.exp(-z.cooling.clip(lower=0)/2)
z["pond_only_term"]=wet*cool*z.pond
z["inversion_only_term"]=wet*cool*z.shallow_hours/12
z["shallow_term"]=wet*cool*z.pond*z.shallow_hours/12
z["shallow05_term"]=wet*cool*z.pond*z.shallow05_hours/12
cols={"pond_only":"pond_only_term","inversion_only":"inversion_only_term","shallow":"shallow_term","shallow05":"shallow05_term"}
coefs=[]
for region,t in z.groupby("region"):
    g=z[z.region!=region]
    X=g[["lee","sea"]].values;y=g.fog.to_numpy()
    prior=np.log([1,.01])
    def objective(theta):
        coef=np.exp(theta);h=X@coef;p=-np.expm1(-h)
        return ((1-y)*h-y*np.log(p)).sum()+.5*np.sum((theta-prior)**2),(X.T@(1-y/p))*coef+theta-prior
    fit=minimize(objective,prior,jac=True,method="L-BFGS-B",bounds=[(-16,5)]*2)
    assert fit.success,fit.message
    h0=X@np.exp(fit.x);ht=t[["lee","sea"]].values@np.exp(fit.x)
    # Verify fixed coastal term and fixed background reproduce the previous sea-only fit.
    assert np.max(np.abs(-np.expm1(-ht)-t.sea_only))<1e-6
    for name,col in cols.items():
        q=g[col].values; pr=np.log(.01)
        def obj(theta):
            b=np.exp(theta[0]);h=h0+b*q;p=-np.expm1(-h)
            return ((1-y)*h-y*np.log(p)).sum()+.5*(theta[0]-pr)**2,np.array([(q@(1-y/p))*b+theta[0]-pr])
        v=minimize(obj,[pr],jac=True,method="L-BFGS-B",bounds=[(-16,5)])
        assert v.success,v.message
        b=np.exp(v.x[0])
        z.loc[t.index,name]=-np.expm1(-ht-b*t[col].values)
        coefs.append([region,name,*np.exp(fit.x),b])
pd.DataFrame(coefs,columns=["region","model","background_coef","sea_coef","valley_coef"]).to_csv(out/"coefficients.csv",index=False)
models=["recal","sea_only","new",*cols]
rows=[];sites=[]
for reg,g in [("all",z),*z.groupby("region")]:
    for name in models:
        f=g.groupby("station")[["fog",name]].mean()
        rows.append([reg,name,len(g),len(f),g.fog.sum(),ap(g.fog,g[name]),auc(g.fog,g[name]),f.fog.corr(f[name],method="spearman"),100*(f.fog-f[name]).abs().mean(),100*(g[name].mean()-g.fog.mean())])
        if reg!="all":
            for st,(obs,p) in f.iterrows():sites.append([reg,name,st,obs,p])
pd.DataFrame(rows,columns="region model n stations fog AP AUC rho mae bias".split()).to_csv(out/"scores.csv",index=False)
pd.DataFrame(sites,columns="region model station obs predicted".split()).to_csv(out/"sites.csv",index=False)
# Paired cluster bootstrap: resample whole station time series, not individual hours.
rng=np.random.default_rng(20261220)
intervals=[]
for reg,g in z.groupby("region"):
    ids=[a.index.to_numpy() for _,a in g.groupby("station")]
    f=g.groupby("station")[["fog","recal","sea_only","shallow"]].mean().to_numpy()
    y=z.fog.to_numpy();p=z[["recal","sea_only","shallow"]].to_numpy()
    vals=[]
    for i in range(300):
        w=rng.integers(0,len(ids),len(ids));j=np.concatenate([ids[k] for k in w])
        if len(np.unique(y[j]))<2:continue
        r=[spearmanr(f[w,0],f[w,k]).statistic for k in range(1,4)]
        a=[ap(y[j],p[j,k]) for k in range(3)]
        vals.append([a[2]-a[0],a[2]-a[1],r[2]-r[0],r[2]-r[1]])
    for name,v in zip(["AP_vs_recal","AP_vs_sea","rho_vs_recal","rho_vs_sea"],np.array(vals).T):
        intervals.append([reg,name,np.nanquantile(v,.025),np.nanquantile(v,.975),np.isfinite(v).sum()])
pd.DataFrame(intervals,columns=["region","metric","lo","hi","valid_draws"]).to_csv(out/"intervals.csv",index=False)
z.to_csv(out/"heldout.csv.gz",index=False)
print(pd.read_csv(out/"scores.csv").to_string(index=False))
