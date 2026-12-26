"""Frozen tree contrasts, equal-site mountain means computed before joining the validation proxy."""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr

out=Path("centered")
out.mkdir(exist_ok=True)
checks,summary,intervals,areas,sites=[],[],[],[],[]
def redistribute(x,label):
    x=x.copy()
    for k,t in x.groupby("area"):
        goal=t.visible.mean()
        shift=goal-t.raw.mean()
        p=t.raw+shift
        if p.min()<0 or p.max()>1:
            lo,hi=-1.,1.
            for _ in range(60):
                shift=(lo+hi)/2
                p=(t.raw+shift).clip(0,1)
                if p.mean()<goal: lo=shift
                else: hi=shift
        assert abs(p.mean()-goal)<1e-12 and p.between(0,1).all()
        x.loc[t.index,"fixed"]=p
        checks.append([label,k,len(t),goal,t.raw.mean(),p.mean(),int(p.isin([0,1]).sum())])
    x["half"]=(x.visible+x.fixed)/2
    return x

def score(d,label,models):
    assert d[models+["truth"]].notna().all().all()
    sites.append(d.assign(panel=label))
    rows=[]
    for k,t in d.groupby("area"):
        assert len(t)>=5
        for m in models:
            r=spearmanr(t.truth,t[m]).statistic
            assert np.isfinite(r)
            rows.append([label,k,len(t),m,100*(t.truth-t[m]).abs().mean(),r])
    areas.extend(rows)
    frame=pd.DataFrame(rows,columns=cols)
    n=frame.groupby("area").n.first().to_numpy()
    idx=np.random.default_rng(1226).integers(len(n),size=(10000,len(n)))
    def vec(metric,m):
        return frame.pivot(index="area",columns="model",values=metric)[m].to_numpy()
    for m in models:
        summary.append([label,m,len(d),len(n),np.average(vec("mae",m),weights=n),vec("rho",m).mean(),100*(d[m]-d.truth).mean()])
    for ref in models[:3]:
        a=vec("mae","fixed")-vec("mae",ref)
        b=vec("rho","fixed")-vec("rho",ref)
        u=np.average(a[idx],weights=n[idx],axis=1)
        v=b[idx].mean(1)
        intervals.append([label,ref,np.average(a,weights=n),*np.quantile(u,[.025,.975]),b.mean(),*np.quantile(v,[.025,.975]),sum(a<0),sum(b>1e-10),sum((a<0)&(b>1e-10))])

cols=["panel","area","n","model","mae","rho"]
d=pd.read_csv("pred/mountain.csv.gz",parse_dates=["utc"])
d=d[d.utc.dt.hour==1].copy()
d["visible"]=d.baseline.where(d.hidden==0)
d["raw"]=d.sat_completed
d["month"]=d.utc.dt.month
s=d.groupby(["area","station","month"])[["raw","visible","baseline"]].mean().dropna()
s=s.groupby(level=[0,1]).filter(lambda g:len(g)==6).groupby(level=[0,1]).mean().reset_index()
s=redistribute(s,"warm")
s.to_csv(out/"all_grid.csv",index=False)
f=pd.read_csv("results/station_metrics.csv")
l=f[f.test=="landsat"]
x=s.merge(l[["area","station","truth","released1030","visible","sat_completed"]],on=["station","area"],suffixes=("","_check"),validate="1:1")
assert len(x)==len(l)==321 and x.area.nunique()==9
assert np.allclose(x.visible,x.visible_check) and np.allclose(x.raw,x.sat_completed)
x=x.drop(columns=["visible_check","sat_completed"])
models=["released1030","visible","raw","baseline","fixed","half"]
score(x,"landsat",models)
score(x[x.groupby("area").station.transform("size")>=10],"min10",models)
for yr,t in f[f.test=="artificial"].groupby("year"):
    t=t[["area","station","truth","zero","visible","filled"]].rename(columns={"filled":"raw"})
    assert len(t)==1042 and t.area.nunique()==16
    score(redistribute(t,str(yr)),str(yr),["zero","visible","raw","fixed","half"])
assert len(summary)==22
pd.concat(sites).to_csv(out/"sites.csv",index=False)
for key,rows,fields in [
    ("means",checks,"panel area n target raw fixed boundary".split()),
    ("areas",areas,cols),
    ("scores",summary,"panel model n areas MAE_pp macro_rho bias_pp".split()),
    ("paired",intervals,"panel ref delta_mae lo_mae hi_mae delta_rho lo_rho hi_rho mae_wins rank_wins both_wins".split())]:
    a=pd.DataFrame(rows,columns=fields)
    a.to_csv(out/(key+".csv"),index=False)
    if key in ("scores","paired"):
        print(a.round(5).to_string(index=False))
