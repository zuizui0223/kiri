"""Out-of-fold ten-minute corrections with zero change to the full-area mean."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from pathlib import Path
out=Path("scores")
out.mkdir(exist_ok=True)
old=pd.read_csv("prior/sites.csv",dtype={"test":str,"panel":str})
d=pd.read_csv("input/nested.csv",dtype={"panel":str}).query("outer==fold").copy()
events=pd.read_csv("opt/tracks.csv.gz",dtype={"panel":str})
assert not events.duplicated(["panel","station","utc"]).any()
assert events.sat_p.between(0,1).all()
duration_rows=[]; rows=[]; sites=[]; summary=[]; paired=[]; audit=[]; prob=[]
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
    h=h.copy()
    def bracket(a,b,l,r):
        return (a*r+b*l)/(l+r)
    h["optical"]=bracket(h.prevalue,h.postvalue,h.prelag,h.postlag)
    h["stationary"]=bracket(h.prestatic,h.poststatic,h.prestaticlag,h.poststaticlag)
    h["gap"]=h.prelag+h.postlag
    h["weighted"]=h["no_wind"]=h["no_decay"]=h.optical
    h["common_static"]=h.stationary.where(h.optical.notna())
    h["common_flow"]=h.optical.where(h.stationary.notna())
    models=["adaptive","weighted","optical","stationary","no_wind","no_decay","common_static","common_flow"]
    for m in models[1:]:
        use=h[m].notna()
        # Blend 25% of the bracketed estimate, and redistribute only on supported epochs.
        signal=h[m].fillna(p)-p
        # Confidence accounts for the vector mismatch and the observed bracket length.
        duration=np.exp(-(h.gap-20)/40)
        agree=(np.exp(-.5*(h.premismatch/5)**2)+np.exp(-.5*(h.postmismatch/5)**2))/2
        fac=pd.Series(1.,index=h.index)
        if m in ["weighted","common_flow","no_decay"]:fac*=agree
        if m in ["weighted","common_flow","no_wind"]:fac*=duration
        if m in ["stationary","common_static"]:fac*=np.exp(-(h.prestaticlag+h.poststaticlag-20)/40)
        cap=.25*fac.where(use,0)
        adjust=cap*signal
        for area,j in h[use].groupby("area").groups.items():
            v=adjust.loc[j].to_numpy()
            q=p.loc[j].to_numpy()
            u=h.loc[j,"weight"].to_numpy()
            limit=cap.loc[j].to_numpy()
            lo,hi=-1.,1.
            for _ in range(48):
                mid=(lo+hi)/2
                shift=np.clip(v+mid*limit,np.maximum(-q,-limit),np.minimum(1-q,limit))
                if np.sum(u*shift)<0:lo=mid
                else:hi=mid
            adjust.loc[j]=shift
        assert (adjust[~use]==0).all() and (p+adjust).between(-1e-12,1+1e-12).all()
        if label!="landsat":
            y=h.truth
            if m=="weighted":
                for low,high in [(20,20),(30,40),(50,100)]:
                    z=use&h.gap.between(low,high)
                    duration_rows.append([tag,low,high,z.sum(),((p-y)**2)[z].mean(),((p+adjust-y)**2)[z].mean()])
            assert y.notna().all()
            prob.append([tag,m,len(h),use.sum(),((p-y)**2).mean(),((p+adjust-y)**2).mean(),((p-y)**2)[use].mean(),((p+adjust-y)**2)[use].mean()])
        inc=(h.weight*adjust).groupby(h.station).sum()
        a[m]=a.adaptive+a.w*a.station.map(inc).fillna(0)
        assert a[m].between(0,1).all()
        for name,t in a.groupby("area"):
            drift=t[m].mean()-t.visible.mean()
            assert abs(drift)<1e-12
            ix=h.area==name
            audit.append([tag,name,m,len(t),drift,ix.sum(),use[ix].sum(),h.pilot[ix].sum(),h.gap[ix&use].mean(),adjust[ix].abs().max(),(t[m]-t.adaptive).abs().max()])
    b=obs[["station","area","truth","adaptive","local"]].merge(a[["station","area"]+models],on=["station","area"],suffixes=("_prev",""),validate="1:1")
    assert len(b)==len(obs) and np.allclose(b.adaptive_prev,b.adaptive,rtol=0,atol=1e-10)
    sites.append(b.assign(test=tag))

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
        base="common_static" if m=="common_flow" else ("weighted" if m in ["no_wind","no_decay","optical"] else "adaptive")
        e=(mae[m]-mae[base]).to_numpy()
        r=(rho[m]-rho[base]).to_numpy()
        paired.append([tag,m,base,np.average(e,weights=n),*np.quantile(np.average(e[ix],axis=1,weights=n[ix]),[.025,.975]),r.mean(),*np.quantile(r[ix].mean(1),[.025,.975]),sum(e< -1e-10),sum(r>1e-10),sum((e< -1e-10)&(r>1e-10))])
cols="test area n model mae rho".split()
for label in ["landsat","2024","2025"]:run(label,5)
run("landsat",10)

for file,values,fields in [("areas",rows,cols),("metrics",summary,"test model n areas MAE_pp rho".split()),("paired",paired,"test model ref delta_MAE lo hi delta_rho low high mae_wins rho_wins both".split()),("checks",audit,"test area model n drift masked active pilot mean_gap max_event_change max_site_change".split())]:
    t=pd.DataFrame(values,columns=fields)
    t.to_csv(out/(file+".csv"),index=False)
    if file in ["metrics","paired"]:print(t.round(6).to_string(index=False))
pd.DataFrame(prob,columns="panel model n supported brier_ref brier brier_ref_supported brier_supported".split()).to_csv(out/"brier.csv",index=False)
pd.DataFrame(duration_rows,columns="panel gap_min gap_max n ref_brier weighted_brier".split()).to_csv(out/"duration.csv",index=False)
pd.concat(sites).to_csv(out/"sites.csv",index=False)

