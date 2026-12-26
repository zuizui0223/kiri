"""Out-of-fold weather corrections with zero change to the full-area mean."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
out=Path("scores")
out.mkdir(exist_ok=True)
old=pd.read_csv("prior/sites.csv",dtype={"test":str,"panel":str})
d=pd.read_csv("input/nested.csv",dtype={"panel":str}).query("outer==fold").copy()
events=pd.read_csv("weather/events.csv.gz",dtype={"panel":str})
assert not events.duplicated(["panel","station","utc"]).any()
assert events.sat_p.between(0,1).all()
rows=[]; sites=[]; summary=[]; paired=[]; audit=[]
def corr(y,p):
    a=rankdata(y); a-=a.mean()
    b=rankdata(p,axis=1); b-=b.mean(1,keepdims=True)
    return b@a/(np.linalg.norm(a)*np.linalg.norm(b,axis=1))

def run(label,min_n):
    tag=label if min_n==5 else "min10"
    obs=old[old.test==tag]
    weights=obs.groupby("area").w.first()
    a=d[(d.panel==label)&d.area.isin(weights.index)].copy()
    a["w"]=a.area.map(weights)
    a["adaptive"]=a.visible+a.w*(a.raw-a.visible-(a.raw-a.visible).groupby(a.area).transform("mean"))
    h=events[(events.panel==label)&events.station.isin(a.station)].copy()
    p=h.sat_p
    models=["adaptive","weather","half_step","omit_wind","omit_valley","omit_base"]
    for m in models[1:]:
        features=[key for key in ["wind","valley","base"] if m!="omit_"+key]
        use=h[features].ne(0).any(axis=1)
        signal=h[features].sum(axis=1).clip(-1,1)
        scale=4*p*(1-p)*use
        w=scale*h.weight
        avg=(signal*w).groupby(h.area).sum()/w.groupby(h.area).sum().replace(0,np.nan)
        adjust=(.025 if m=="half_step" else .05)*scale*(signal-h.area.map(avg.fillna(0)))
        assert (adjust[~use]==0).all() and adjust.abs().max()<=.1000001 and (p+adjust).between(0,1).all()
        inc=(h.weight*adjust).groupby(h.station).sum()
        a[m]=a.adaptive+a.w*a.station.map(inc).fillna(0)
        assert a[m].between(0,1).all()
        for name,t in a.groupby("area"):
            drift=t[m].mean()-t.visible.mean()
            assert abs(drift)<1e-12
            ix=h.area==name
            audit.append([tag,name,m,len(t),drift,ix.sum(),use[ix].sum(),adjust[ix].abs().max(),(t[m]-t.adaptive).abs().max()])
    b=obs[["station","area","truth","adaptive","local"]].merge(a[["station","area"]+models],on=["station","area"],suffixes=("_prev",""),validate="1:1")
    assert len(b)==len(obs) and np.allclose(b.adaptive_prev,b.adaptive,rtol=0,atol=1e-10)
    sites.append(b.assign(test=tag))
    models.append("local")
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
        base="adaptive" if m in ("weather","half_step","local") else "weather"
        e=(mae[m]-mae[base]).to_numpy()
        r=(rho[m]-rho[base]).to_numpy()
        paired.append([tag,m,base,np.average(e,weights=n),*np.quantile(np.average(e[ix],axis=1,weights=n[ix]),[.025,.975]),r.mean(),*np.quantile(r[ix].mean(1),[.025,.975]),sum(e< -1e-10),sum(r>1e-10),sum((e< -1e-10)&(r>1e-10))])
cols="test area n model mae rho".split()
for label in ["landsat","2024","2025"]:run(label,5)
run("landsat",10)

for file,values,fields in [("areas",rows,cols),("metrics",summary,"test model n areas MAE_pp rho".split()),("paired",paired,"test model ref delta_MAE lo hi delta_rho low high mae_wins rho_wins both".split()),("checks",audit,"test area model n drift masked active max_event_change max_site_change".split())]:
    t=pd.DataFrame(values,columns=fields)
    t.to_csv(out/(file+".csv"),index=False)
    if file in ["metrics","paired"]:print(t.round(6).to_string(index=False))
pd.concat(sites).to_csv(out/"sites.csv",index=False)
