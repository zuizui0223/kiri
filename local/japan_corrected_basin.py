from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score as ap,roc_auc_score as auc
out=Path("out");out.mkdir(exist_ok=True)
cal=pd.read_csv("frequency/coefficients.csv");att=pd.read_csv("attribution/attribution_coefficients.csv")
folds=["central","north","northeast","southwest"]

def reconcile(p,target):
    z=logit(np.clip(p,1e-8,1-1e-8));lo=-40.;hi=40.
    target=np.clip(target,1e-8,1-1e-8)
    for _ in range(55):
        mid=(lo+hi)/2
        if expit(z+mid).mean()<target:lo=mid
        else:hi=mid
    q=expit(z+(lo+hi)/2)
    assert abs(q.mean()-target)<1e-9
    return q
# Corrected Japan-only geometry calibration: derive rate features from separate geometry column.
from scipy.optimize import minimize
j=pd.read_csv("japan_cv/predictions.csv.gz").dropna(subset=["fog"]).copy()
j["raw"]=j.fog_blocked_full_raw.clip(1e-8,1-1e-8)
j["budget"]=j.fog_blocked_full_budget.clip(1e-8,1-1e-8)
j["basin_prob"]=j.fog_blocked_full_basin15.clip(1e-8,1-1e-8)
js=j.groupby(["year","region","station"],sort=False).agg(n=("fog","size"),events=("fog","sum"),raw=("raw","mean"),budget=("budget","mean"),geom=("basin15","first"),legacy=("basin_prob","first")).reset_index()
js["contrast"]=logit(js.budget)-logit(js.raw);js["lograw"]=logit(js.raw)
gc={}
for reg in folds:
    t=js[(js.year==2022)&(js.region!=reg)]
    names=["contrast","geom"];mu=t[names].mean();sd=t[names].std().clip(lower=1e-6)
    X=np.column_stack([np.ones(len(t)),t.lograw,(t[names]-mu)/sd]); nn=t.n.to_numpy(); y=t.events.to_numpy()
    prior=np.array([0.,1.,0.,0.]);pen=np.array([.01,2.,4.,4.])
    def obj(b):
        z=X@b;d=b-prior
        return np.sum(nn*np.logaddexp(0,z)-y*z)+.5*np.sum(pen*d**2),X.T@(nn*expit(z)-y)+pen*d
    fit=minimize(obj,prior,jac=True,method="L-BFGS-B",bounds=[(-20,20),(0,4),(-4,4),(-4,4)],options={"maxiter":1000,"ftol":1e-12})
    assert fit.success
    # Audit original model input: probability at first available record, not geom.
    old=cal[(cal.region==reg)&(cal.model=="target_local")].iloc[0]
    assert abs(t.legacy.mean()-old.basin_mean)<1e-8 and abs(t.legacy.std()-old.basin_sd)<1e-8
    assert abs(t.contrast.mean()-old.contrast_mean)<1e-8 and abs(t.contrast.std()-old.contrast_sd)<1e-8
    gc[reg]=(fit.x,mu,sd)
pd.DataFrame([dict(region=r,intercept=b[0],raw_slope=b[1],contrast_coef=b[2],geom_coef=b[3],contrast_mean=m.contrast,contrast_sd=d.contrast,geom_mean=m.geom,geom_sd=d.geom) for r,(b,m,d) in gc.items()]).to_csv(out/"corrected_geometry_coefficients.csv",index=False)


from scipy.stats import rankdata
assert j.groupby("station").basin15.nunique().eq(1).all()
ref=pd.read_csv("attribution/attribution_scores.csv")
rng=np.random.default_rng(20261224)
scores=[]
intervals=[]
B=2000
models=["base","contrast","geom","joint"]
def rank_corr(a,b):
    x=rankdata(a,axis=1); y=rankdata(b,axis=1)
    x-=x.mean(1,keepdims=True); y-=y.mean(1,keepdims=True)
    with np.errstate(invalid="ignore"):
        return (x*y).sum(1)/np.sqrt((x*x).sum(1)*(y*y).sum(1))
for yr in [2024,2025]:
    d=j[j.year==yr].copy()
    for (reg,station),q in d.groupby(["region","station"]):
        a=att[att.region==reg].set_index("variant")
        b,m,s=gc[reg]
        lr=logit(q.raw.mean())
        dc=(logit(q.budget.mean())-lr-m.contrast)/s.contrast
        dg=(q.basin15.iloc[0]-m.geom)/s.geom
        target=expit(b@[1,lr,dc,dg])
        for k in models:
            if k in ["base","contrast"]:
                v=a.loc[k]
                rate=expit(v.intercept+v.raw_slope*lr+(v.contrast*dc if k=="contrast" else 0))
            else:
                rate=target
            d.loc[q.index,k]=reconcile(q.budget if k=="joint" else q.raw,rate)
    d.to_csv(out/f"pred_{yr}.csv.gz",index=False)
    for group,t in [("all",d),("no_north",d[d.region!="north"]),("eligible",d[d.area>0])]:
        st=t.groupby(["region","station"])[["fog"]+models].mean().reset_index()
        ix=st.set_index("station").index.get_indexer(t.station)
        draws=[]
        for reg,h in st.groupby("region"):
            u=h.index.to_numpy()
            draws.append(np.vstack([u,rng.choice(u,(B,len(u)))]))
        ids=np.hstack(draws)
        weights=np.array([np.bincount(row,minlength=len(st)) for row in ids])
        vals={}
        for k in models:
            obs=st.fog.to_numpy(); pred=st[k].to_numpy()
            mae=100*np.abs(pred-obs)[ids].mean(1)
            rho=np.nanmean([rank_corr(obs[z],pred[z]) for z in draws if z.shape[1]>=3],axis=0)
            # Compress tied scores and count all preceding observations at event thresholds.
            prob=t[k].to_numpy(); event=t.fog.to_numpy()==1
            thresholds=-np.unique(-prob[event])
            bins=np.searchsorted(-thresholds,-prob,side="left")
            def counts(mask):
                mat=np.zeros((len(st),len(thresholds)+1))
                np.add.at(mat,(ix[mask],bins[mask]),1)
                return weights@mat[:,:-1]
            hit=counts(event);tot=counts(np.ones(len(t),bool)).cumsum(1)
            precision=hit.cumsum(1)/np.maximum(tot,1)
            AP=(hit*precision).sum(1)/hit.sum(1)
            assert np.isclose(AP[0],ap(event,prob))
            vals[k]=np.column_stack([AP,rho,mae])
            scores.append([yr,group,k,len(st),event.sum(),*vals[k][0]])
            if group=="all" and k in ["base","contrast"]:
                old=ref[(ref.year==yr)&(ref.group==group)&(ref.variant==k)].iloc[0]
                assert np.allclose(vals[k][0],[old.AP,old.macro_rho,old.mae],atol=1e-7),scores[-1]
        for k,base in [("geom","contrast"),("joint","geom"),("contrast","base")]:
            for metric,v in zip(["AP","macro_rho","mae_pp"],(vals[k]-vals[base]).T):
                intervals.append([yr,group,k,base,metric,v[0],*np.nanquantile(v[1:],[.025,.975]),np.isfinite(v[1:]).sum()])
for name,data,cols in [("scores",scores,"year group model stations events AP macro_rho mae_pp"),("intervals",intervals,"year group model reference metric delta lo hi valid")]:
    df=pd.DataFrame(data,columns=cols.split())
    df.to_csv(out/(name+".csv"),index=False)
    print(df[df.group=="all"].to_string(index=False))
