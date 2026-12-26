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
        fits.append([tag,outer,len(tr.area.unique()),*coef])
        te["w"]=te.area.map(w)
        te["adaptive"]=te.visible+te.w*(te.fixed-te.visible)
        te["constant"]=te.visible+(.5+(target-.5).sum()/(len(target)+2))*(te.fixed-te.visible)
        for j,feature in enumerate(features):
            keep=np.arange(5)!=j
            Z=A[:,keep]
            c=np.linalg.solve(Z.T@Z+np.diag([8,8,8,2]),Z.T@(target.to_numpy()-.5))
            reduced=(.5+scaled.iloc[:,keep]@c).clip(0,1)
            te["omit_"+feature]=te.visible+te.area.map(reduced)*(te.fixed-te.visible)
        parts.append(te)
    b=pd.concat(parts)
    assert not b.station.duplicated().any()
    assert len(b)==dict(landsat=321,min10=316).get(tag,1042)
    weights=b.groupby("area").w.first()
    full["adaptive"]=full.visible+full.area.map(weights)*(full.fixed-full.visible)
    check=full[full.area.isin(weights.index)].groupby("area")[["adaptive","visible"]].mean()
    assert (check.adaptive-check.visible).abs().max()<1e-12
    sites.append(b.assign(test=tag))
    models=["half","adaptive","constant","visible","fixed"]+(["released1030"] if label=="landsat" else [])
    models+=["omit_"+key for key in features]
    for name,u in b.groupby("area"):
        for m in models:
            rows.append([tag,name,len(u),m,u.w.iloc[0],100*(u[m]-u.truth).abs().mean(),corr(u.truth,u[m].to_numpy()[None,:])[0],check.loc[name,"adaptive"]-check.loc[name,"visible"]])
    g=pd.DataFrame(rows,columns=cols)
    g=g[g.test==tag]
    assert np.isfinite(g.rho).all()
    n=g.groupby("area").n.first().to_numpy()
    ix=np.random.default_rng(1226).integers(0,len(n),(10000,len(n)))
    mae=g.pivot(index="area",columns="model",values="mae")
    rho=g.pivot(index="area",columns="model",values="rho")
    for m in models+["constant_vs_adaptive"]:
        if m=="constant_vs_adaptive":
            mae[m]=mae.constant
            rho[m]=rho.constant
        if m!="constant_vs_adaptive": summary.append([tag,m,len(b),len(n),np.average(mae[m],weights=n),rho[m].mean()])
        if m=="half": continue
        base='half' if m in ['adaptive','constant'] else 'adaptive'
        e=(mae[m]-mae[base]).to_numpy()
        r=(rho[m]-rho[base]).to_numpy()
        paired.append([tag,m,base,np.average(e,weights=n),*np.quantile(np.average(e[ix],axis=1,weights=n[ix]),[.025,.975]),r.mean(),*np.quantile(r[ix].mean(1),[.025,.975]),sum(e<0),sum(r>1e-10),sum((e<0)&(r>1e-10))])
cols="test area n model adaptive_weight mae rho mean_drift".split()
for label in ["landsat","2024","2025"]:run(label,5)
run("landsat",10)
for file,values,names in [("areas",rows,cols),("metrics",summary,"test model n areas MAE_pp rho".split()),("paired",paired,"test model ref delta_MAE lo hi delta_rho low high mae_wins rho_wins both".split()),("fits",fits,["test","fold","n_train",*features,"intercept"])]:
    t=pd.DataFrame(values,columns=names)
    t.to_csv(out/(file+".csv"),index=False)
    if file in ["metrics","paired"]:print(t.round(6).to_string(index=False))
pd.concat(sites).to_csv(out/"sites.csv",index=False)
f.to_csv(out/"features.csv",index=False)
