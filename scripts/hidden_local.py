"""Nested out-of-area strength estimation. No test outcome enters choice of weight."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
out=Path("scores")
out.mkdir(exist_ok=True)
d=pd.read_csv("input/nested.csv",dtype={"panel":str})
f=pd.read_csv("input/features.csv",dtype={"panel":str})
ref=pd.read_csv("docs/hidden_v13/mountain_sites.csv")
features=["base","relief","wind","cover"]
k=["panel","outer","area"]
d["fixed"]=d.raw+d.groupby(k).visible.transform("mean")-d.groupby(k).raw.transform("mean")
assert d.fixed.between(0,1).all()
d["half"]=(d.visible+d.fixed)/2
rows=[]; sites=[]; summary=[]; paired=[]; fits=[]
def corr(y,p):
    a=rankdata(y); a-=a.mean()
    b=rankdata(p,axis=1); b-=b.mean(1,keepdims=True)
    return b@a/(np.linalg.norm(a)*np.linalg.norm(b,axis=1))
def best(t):
    w=np.linspace(0,1,21)
    y=t.truth.to_numpy()
    p=t.visible.to_numpy()+w[:,None]*(t.fixed-t.visible).to_numpy()
    loss=np.abs(p-y).mean(1)/.10+1-corr(y,p)
    return w[np.argmin(loss+1e-10*abs(w-.5))]

local=pd.read_csv("input/local.csv",dtype={"panel":str})
groups={"wind":["windward","lee","shelter"],"landform":["tpi","valley"],"cloud":["contact","cross","no_base"],"inversion":["above","below","near_inv","strength","inv"]}
names=sum(groups.values(),[])
d=d.merge(local,on=["area","station","panel"],how="left",validate="m:1")
assert not d[names].isna().any().any()
# Relative terrain and atmospheric predictors are defined on the entire available grid.
d[names]=d[names]-d.groupby(k)[names].transform("mean")
audit=[]
def center(t,w):
    delta=(t.fixed-t.visible)*w
    pred=t.visible+delta-delta.groupby(t.area).transform("mean")
    for name,g in t.groupby("area"):
        v=pred.loc[g.index]
        if v.min()<0 or v.max()>1:
            lo,hi=-1.,1.
            for _ in range(60):
                mid=(lo+hi)/2
                p=(v+mid).clip(0,1)
                if p.mean()<g.visible.mean():lo=mid
                else:hi=mid
            pred.loc[g.index]=p
    return pred
def run(label,min_n):
    a=d[d.panel==label].copy()
    x=f[f.panel==label].set_index("area")
    full=a[a.outer==a.fold].copy()
    if label=="landsat":
        a=a.drop(columns="truth").merge(ref[["area","station","truth","released1030"]],on=["area","station"],validate="m:1")
    a=a[a.groupby(["outer","area"]).station.transform("size")>=min_n]
    tag=label if min_n==5 else "min10"
    parts=[]
    for outer,t in a.groupby("outer"):
        tr=t[t.fold!=outer]
        te=t[t.fold==outer].copy()
        if te.empty: continue
        assert set(tr.area).isdisjoint(te.area)
        target=pd.Series({name:best(u) for name,u in tr.groupby("area")})
        z=x.loc[target.index,features]
        scaled=(x[features]-z.mean())/z.std(ddof=0).replace(0,1)
        scaled["intercept"]=1.
        A=scaled.loc[target.index].to_numpy()
        coef=np.linalg.solve(A.T@A+np.diag([8,8,8,8,2]),A.T@(target.to_numpy()-.5))
        w=(.5+scaled@coef).clip(0,1)

        # Fit a within-area residual regression on training mountains only.
        # Delta is the tree redistribution at full strength. Centering removes area offsets.
        sd=tr[names].std(ddof=0).replace(0,1)
        test=full[full.area.isin(te.area)].copy()
        test["w"]=test.area.map(w)
        test["adaptive"]=test.visible+test.w*(test.fixed-test.visible)
        observed=tr.truth-tr.visible-tr.area.map(w)*(tr.fixed-tr.visible)
        y=(observed-observed.groupby(tr.area).transform("mean"))/.05
        design=tr[names].div(sd).clip(-3,3).mul((tr.fixed-tr.visible)/.05,axis=0)
        design-=design.groupby(tr.area).transform("mean")
        sample=1/tr.groupby("area").station.transform("size")
        for model,omit in [("local",[])]+[("omit_"+key,val) for key,val in groups.items()]:
            cols1=[name for name in names if name not in omit]
            X=design[cols1].to_numpy()
            B=X.T*sample.to_numpy()
            c=np.linalg.solve(B@X+np.eye(len(cols1))*2,B@y.to_numpy())
            wt=(test.w+test[cols1].div(sd[cols1]).clip(-3,3)@c).clip(0,1)
            test[model]=center(test,wt)
            if model=="local":
                test["site_weight"]=wt
                fits.append([tag,outer,len(target),*c])
        for name,u in test.groupby("area"):
            for m in ["local","adaptive"]+["omit_"+key for key in groups]:
                drift=u[m].mean()-u.visible.mean()
                assert abs(drift)<1e-12 and u[m].between(0,1).all()
                audit.append([tag,name,m,len(u),drift,u.w.mean(),u.site_weight.min(),u.site_weight.max()])
        parts.append(te[["area","station","truth"]].merge(test.drop(columns="truth"),on=["area","station"],validate="1:1"))

    b=pd.concat(parts)
    assert len(b)==dict(landsat=321,min10=316).get(tag,1042) and not b.station.duplicated().any()
    sites.append(b.assign(test=tag))
    models=["adaptive","local","half"]+["omit_"+key for key in groups]
    for name,u in b.groupby("area"):
        for m in models:
            rows.append([tag,name,len(u),m,100*(u[m]-u.truth).abs().mean(),corr(u.truth,u[m].to_numpy()[None,:])[0]])
    g=pd.DataFrame(rows,columns=cols)
    g=g[g.test==tag]
    assert np.isfinite(g.rho).all()
    n=g.groupby("area").n.first().to_numpy()
    ix=np.random.default_rng(1226).integers(0,len(n),(10000,len(n)))
    mae=g.pivot(index="area",columns="model",values="mae")
    rho=g.pivot(index="area",columns="model",values="rho")
    for m in models:
        summary.append([tag,m,len(b),len(n),np.average(mae[m],weights=n),rho[m].mean()])
        if m=="adaptive":continue
        base="adaptive" if m=="local" else "local"
        e=(mae[m]-mae[base]).to_numpy()
        r=(rho[m]-rho[base]).to_numpy()
        paired.append([tag,m,base,np.average(e,weights=n),*np.quantile(np.average(e[ix],axis=1,weights=n[ix]),[.025,.975]),r.mean(),*np.quantile(r[ix].mean(1),[.025,.975]),sum(e< -1e-10),sum(r>1e-10),sum((e< -1e-10)&(r>1e-10))])
cols="test area n model mae rho".split()
for label in ["landsat","2024","2025"]:run(label,5)
run("landsat",10)
old=pd.read_csv("docs/hidden_adaptive/metrics.csv",dtype={"test":str})
for tag,m,n,a,e,r in summary:
    if m=="adaptive":
        prev=old[(old.test==tag)&(old.model==m)].iloc[0]
        assert abs(prev.MAE_pp-e)<1e-7 and abs(prev.rho-r)<1e-7
for file,values,fields in [("areas",rows,cols),("metrics",summary,"test model n areas MAE_pp rho".split()),("paired",paired,"test model ref delta_MAE lo hi delta_rho low high mae_wins rho_wins both".split()),("fits",fits,["test","fold","n_train",*names]),("checks",audit,"test area model n drift area_w local_min local_max".split())]:
    t=pd.DataFrame(values,columns=fields)
    t.to_csv(out/(file+".csv"),index=False)
    if file in ["metrics","paired"]:print(t.round(6).to_string(index=False))
pd.concat(sites).to_csv(out/"sites.csv",index=False)
