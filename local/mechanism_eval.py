"""Out-of-region test of fixed Kyushu lee model with saturation-only frequency."""
import numpy as np,pandas as pd
from scipy.special import logit,expit,softmax
from scipy.optimize import brentq
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
from pathlib import Path
from functools import lru_cache
out=Path("out");out.mkdir(exist_ok=True)
loc=pd.read_csv("frozen/sites.csv")
def es(t):return 611.2*np.exp(17.67*(t-273.15)/(t-29.65))
missing=set()
@lru_cache(None)
def tile(i,j):
    file=Path(f"frozen/tile{i}_{j}.npz")
    if not file.exists():
        missing.add((i,j))
        return np.zeros((1,1)),None
    with np.load(file) as s:return s["data"],s["inv"]
def relief(X,Y,U,V):
    # Actual distance bounded by 1 h travel.
    D=np.minimum(10000,np.hypot(U,V)*3600)
    dx=-U/np.maximum(.001,np.hypot(U,V))*D/(111320*np.cos(np.radians(Y)))
    dy=-V/np.maximum(.001,np.hypot(U,V))*D/111320
    frac=np.linspace(0,1,115)
    x=X[:,None]+dx[:,None]*frac
    y=Y[:,None]+dy[:,None]*frac
    a=np.zeros_like(x)
    for key in np.unique(y.astype(int)*1000+x.astype(int)):
        i,j=divmod(int(key),1000)
        sel=(y.astype(int)==i)&(x.astype(int)==j)
        arr,inv=tile(i,j)
        if inv is None:continue
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=arr[np.clip(row.astype(int),0,arr.shape[0]-1),np.clip(col.astype(int),0,arr.shape[1]-1)]
    assert np.isfinite(a).all() and a.min()>-500
    return X+dx,Y+dy,D,a
def interp(rows,z):
    return np.array([[np.interp(h,r[0],v) for v in r] for r,h in zip(rows,z)]).T
frames=[]
for part in range(20):
    with np.load(f"met/met{part}.npz") as m:
        times=pd.DatetimeIndex(m["times"])
        air,surf=m["air"],m["surface"]
        points={tuple(p):i for i,p in enumerate(m["pts"])}
    d=loc.merge(pd.DataFrame(dict(utc=times)),how="cross")
    t=times.get_indexer(d.utc)
    def at(X,Y,arr):
        i,j=(4*Y).astype(int),(4*X).astype(int)
        r=0.
        for di in [0,1]:
            for dj in [0,1]:
                pos=np.array([points[p] for p in zip(i+di,j+dj)])
                wt=(1-abs(4*Y-i-di))*(1-abs(4*X-j-dj))
                vals=arr[t,:,pos]
                r=r+wt.reshape((-1,)+(1,)*(vals.ndim-1))*vals
        return r
    X,Y=d.LONGITUDE.values,d.LATITUDE.values
    T,D,R=at(X,Y,surf).T
    d["raw"]=np.minimum(100,100*es(D)/es(T))
    R=np.maximum(0,R*1000)
    d["rain_opt"]=np.log1p(1.1*(R/18)**.75)
    d["br"]=np.expm1(d.rain_opt)
    d["rain_km"]=K/(K/50+d.br)
    vals=at(X,Y,air)[:,:,::-1]
    dem=relief(X,Y,np.zeros_like(X),np.zeros_like(Y))[3][:,0]
    d["dem"]=dem
    H=dem+2
    u,v=interp(vals,H)[5:7]
    xx,yy,dist,ridge=relief(X,Y,u,v)

    up=at(xx,yy,air)[:,:,::-1]
    source=interp(up,H)
    near=interp(vals,H+100)
    surf=interp(vals,H)
    moist=expit((d.raw.values-90)/4)
    speed=np.hypot(u,v)
    sea=(ridge<=0.5).mean(axis=1)
    d["marine"]=sea*moist*np.minimum(speed/3,1)*np.exp(-dem.clip(0)/250)
    depression=np.maximum(0,ridge.max(axis=1)-dem)
    d["valley"]=moist*np.exp(-speed/3)*expit((near[3]-T)/1.5)*(1-np.exp(-depression/100))
    rise=np.maximum(dem-ridge[:,-1],0)
    d["mountain"]=moist*(1-np.exp(-rise/150))*np.sqrt(source[1].clip(0,1))*np.minimum(speed/3,1)
    frames.append(d[["station","utc","marine","valley","mountain"]])
from scipy.optimize import minimize
z=pd.concat(frames).merge(pd.read_csv("prior/scored.csv.gz",parse_dates=["utc"]),on=["station","utc"],validate="1:1")
process=["marine","valley","mountain"]
scores=[];shares=[];sites=[]
for reg,test in z.groupby("region"):
    train=z[z.region!=reg]
    for model,cols in [("lee",[]),("recal",[]),("mechanisms",process)]:
        def design(d):
            return np.column_stack([d.lee.to_numpy(),*[d[k].values for k in cols]])
        X=design(train)
        def objective(theta):
            b=np.exp(theta)
            hazard=X@b
            p=-np.expm1(-hazard)
            y=train.fog.values
            return np.sum((1-y)*hazard-y*np.log(p))+np.sum((theta-np.log([1]+[.01]*len(cols)))**2)/2, (X.T@(1-y/p))*b+(theta-np.log([1]+[.01]*len(cols)))
        if model=="lee":p=test.lee.values
        else:
            opt=minimize(objective,np.log([1]+[.01]*len(cols)),jac=True,method="L-BFGS-B",bounds=[(-16,5)]*(1+len(cols)))
            assert opt.success,opt.message
            terms=design(test)*np.exp(opt.x)
            p=-np.expm1(-terms.sum(axis=1))
            if cols:
                frac=terms/terms.sum(axis=1)[:,None]
                contrib=p[:,None]*frac
                shares.append([reg,*((contrib.sum(axis=0)/p.sum())*100)])
                for j,k in enumerate(["background",*cols]):z.loc[test.index,"share_"+k]=frac[:,j]
        z.loc[test.index,model]=p
for reg,g in [("all",z),*z.groupby("region")]:
    for model in ["lee","recal","mechanisms"]:
        f=g.groupby("station")[["fog",model]].mean()
        scores.append([reg,model,len(f),len(g),g.fog.sum(),ap(g.fog,g[model]),auc(g.fog,g[model]),f.fog.corr(f[model],method="spearman"),100*(f.fog-f[model]).abs().mean()])
        if reg!="all":
            for st,row in f.iterrows():sites.append([reg,st,model,*row])
pd.DataFrame(scores,columns="region model stations n fog AP AUC rho mae".split()).to_csv(out/"scores.csv",index=False)
pd.DataFrame(shares,columns=["region","background",*process]).to_csv(out/"shares.csv",index=False)
pd.DataFrame(sites,columns="region station model observed predicted".split()).to_csv(out/"sites.csv",index=False)
z.to_csv(out/"heldout.csv.gz",index=False)
