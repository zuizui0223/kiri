"""RF40A: frozen static logit offsets; orthogonalized fog benefit and opportunity.
No biological outcome used to define physical predictors, no release change.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import rf37_fern_traits as r
O=Path("rf40a");O.mkdir(exist_ok=True)
C=r.BASE+r.A+r.S+r.H+r.D
W=["rain_frac","vpd_mean","sw_mean","temp_mean","rain_wetlight","rain_dry48"]
PERS=["combined","2018","2019"]
def make_features():
    D=pd.read_csv("continuous/stratum_metrics.csv")
    assert len(D)==1506 and D.groupby(["year","k"]).size().eq(3).all()
    for typ in ["actual","shuffle"]:
        D[f"{typ}_drygain"]=D.rain_dry48-D[f"{typ}_dry48"]
        D[f"{typ}_lightgain"]=D[f"{typ}_wetlight"]-D.rain_wetlight
        assert (D[[f"{typ}_drygain",f"{typ}_lightgain"]]>=-1e-6).all().all()
    F={}
    for per in PERS:
        z=D if per=="combined" else D[D.year==int(per)]
        if per=="combined":z=z.groupby(["site","k","weight"],as_index=False)[[x for x in z if x.endswith("gain")]].mean()
        assert len(z)==753 and np.allclose(z.groupby("k").weight.sum(),1)
        cols=[x for x in z if x.endswith("gain")]
        mean=z[cols].multiply(z.weight,axis=0).assign(k=z.k).groupby("k").sum()
        tail=z.groupby("k")[cols].max()-mean
        tail.columns=[x+"_tail" for x in tail]
        f=pd.read_csv(f"continuous/region_{per}.csv").merge(mean.join(tail),on="k",validate="1:1",sort=False)
        F[per]=f
    assert all(np.array_equal(F["combined"].k,x.k) for x in F.values())
    F["combined"].to_csv(O/"regional_opportunity.csv",index=False)
    return F
def residual(F,train,c,y):
    """One train-only nuisance regression per group of new predictors, same
    transformation for future-year features; no outcome or heldout grids."""
    A=F["combined"];sx=StandardScaler().fit(A.iloc[train][c]);X=sx.transform(A[c])
    sy=StandardScaler().fit(A.iloc[train][y]);Y=sy.transform(A[y])
    m=Ridge(alpha=10.).fit(X[train],Y[train])
    res={k:sy.transform(d[y])-m.predict(sx.transform(d[c])) for k,d in F.items()}
    sr=StandardScaler().fit(res["combined"][train])
    return {k:np.clip(sr.transform(a),-3,3).astype(np.float32) for k,a in res.items()}
def centered(a,I):
    z=a[I];return z-z[:,[0]]
def fit_offset(Z,offset,Y):
    B=Z.astype(np.float64,copy=False);d=B.shape[-1];flat=B.reshape(-1,d)
    def obj(co):
        u=(flat@co).reshape(-1,4)+offset;l=logsumexp(u,axis=1)
        p=np.exp(u-l[:,None])*Y[:,None]
        return float(Y@(l-u[:,0])+.04*(co@co)),flat.T@p.ravel()-B[:,0,:].T@Y+.08*co
    out=minimize(obj,np.zeros(d),jac=True,method="L-BFGS-B",options={"maxiter":150,"ftol":1e-8})
    assert out.success,out.message
    return out.x
def panel(F,T,I,J,name):
    G=F["combined"];block=G.block.to_numpy()[I[:,0]];gen=np.array([x.split("_")[0] for x in T.index])[J]
    reg=r.folds(block);tax=r.folds(gen)
    # For each arm, preserve equal dimensions between physical and shuffled exposure.
    arms=["static","weather"]
    for p in ["actual","shuffle"]:
        arms += [p+"_mean",p+"_opportunity",p+"_trait"]
    scores=[];coefs=[]
    for mode in ["region","genus","joint"]:
        if mode=="joint":
            fs=[]
            for _,rt in reg:
                for _,gt in tax:
                    a=np.isin(block,block[rt]);b=np.isin(gen,gen[gt]);te=np.flatnonzero(a&b)
                    if len(te):fs.append((np.flatnonzero(~a&~b),te))
        else:fs=reg if mode=="region" else tax
        pred={k:{a:np.full(len(I),np.nan) for a in arms} for k in PERS}
        ranks={k:{a:np.full(len(I),np.nan) for a in arms} for k in PERS}
        for f,(tr,te) in enumerate(fs):
            if mode!="genus":assert not set(block[tr])&set(block[te])
            if mode!="region":assert not set(gen[tr])&set(gen[te])
            train=np.unique(I[tr]);cat=T[r.TRAITS].to_numpy()[J].astype(np.float32)
            if name=="anatomy":
                t=np.log1p(T[["age_mya","cellwall_um","chloroplast_surface"]].to_numpy(float))
                t=np.clip(StandardScaler().fit(t[np.unique(J[tr])]).transform(t)[J],-3,3).astype(np.float32)
                v=np.column_stack([cat,t[:,0]]);inter=t[:,1:3]
            elif name=="lma_narea":
                t=T[["log_lma","log_narea"]].to_numpy(float)
                inter=np.clip(StandardScaler().fit(t[np.unique(J[tr])]).transform(t)[J],-3,3).astype(np.float32);v=cat
            else:inter=np.repeat(T.filmy.to_numpy()[J,None],2,axis=1);v=cat
            sc=StandardScaler().fit(G.iloc[train][C])
            c=centered(sc.transform(G[C]).astype(np.float32),I)
            base=np.concatenate([c,(c[:,:,:,None]*v[:,None,None,:]).reshape(len(I),4,-1)],axis=2)
            coef=r.fit(base[tr],r.weights(J[tr]));s=base@coef
            off={"static":{k:s for k in PERS}}
            ww={k:centered(a,I) for k,a in residual(F,train,C,W).items()}
            m=fit_offset(ww["combined"][tr],s[tr],r.weights(J[tr]))
            off["weather"]={k:s+z@m for k,z in ww.items()}
            for typ in ["actual","shuffle"]:
                y=[f"{typ}_drygain",f"{typ}_lightgain",f"{typ}_drygain_tail",f"{typ}_lightgain_tail"]
                # Residualize gain against both static and weather covariates.
                z={k:centered(a,I) for k,a in residual(F,train,C+W,y).items()}
                for arm in ["mean","opportunity","trait"]:
                    namearm=typ+"_"+arm
                    if arm=="mean":Z={k:a[:,:,:2] for k,a in z.items()}
                    elif arm=="opportunity":Z=z
                    else:Z={k:np.concatenate([a,a[:,:,:2]*inter[:,None,:]],axis=2) for k,a in z.items()}
                    beta=fit_offset(Z["combined"][tr],off["weather"]["combined"][tr],r.weights(J[tr]))
                    off[namearm]={k:off["weather"][k]+a@beta for k,a in Z.items()}
                    for q,val in enumerate(beta):coefs.append(dict(panel=name,mode=mode,fold=f,arm=namearm,term=q,coef=val))
            for a in arms:
                for k in PERS:
                    u=off[a][k][te];pred[k][a][te]=logsumexp(u,axis=1)-u[:,0]
                    ranks[k][a][te]=((u[:,1:]<u[:,[0]])+.5*(u[:,1:]==u[:,[0]])).mean(1)
            print("RF40A",name,mode,f,len(tr),len(te),flush=True)
        groups=gen if mode=="genus" else block
        subsets=[("all",np.ones(len(I),bool))]
        if name=="morphology":subsets.append(("filmy",T.filmy.to_numpy()[J]==1))
        for subset,k in subsets:
            wt=r.weights(J[k])
            for per in PERS:
                for arm in arms:
                    p=pred[per];assert np.isfinite(p[arm]).all()
                    d=p[arm][k]-p["static"][k];lo,hi=r.bootstrap(d,groups[k],wt)
                    sh=arm.replace("actual","shuffle") if arm.startswith("actual") else arm
                    v=p[arm][k]-p[sh][k];sl,shh=r.bootstrap(v,groups[k],wt)
                    scores.append(dict(panel=name,mode=mode,subset=subset,period=per,arm=arm,nll=wt@p[arm][k],rank=wt@ranks[per][arm][k],delta_static=wt@d,lo=lo,hi=hi,delta_shuffle=wt@v,shuffle_lo=sl,shuffle_hi=shh,sets=k.sum(),taxa=len(set(J[k]))))
    return scores,coefs
def main():
    F=make_features();G=pd.read_csv("prep/grids.csv");assert np.array_equal(G.k,F["combined"].k)
    T=pd.read_csv("prep/traits.csv",index_col=0);q=np.load("prep/choices.npz");I=q["I"];J=q["J"]
    rows=[];coefs=[]
    for name,file,cols in [("morphology",None,[]),("anatomy","anatomy/measured_traits.csv",["age_mya","cellwall_um","chloroplast_surface"]),("lma_narea","lma/measured_traits.csv",["log_lma","log_narea"])]:
        A=T if not file else T.join(pd.read_csv(file,index_col=0)[cols])
        k=np.ones(len(I),bool) if not cols else A[cols].notna().all(axis=1).to_numpy()[J]
        ix,jj=np.unique(J[k],return_inverse=True)
        a,b=panel(F,A.iloc[ix],I[k],jj,name);rows+=a;coefs+=b
        pd.DataFrame(rows).to_csv(O/"scores.csv",index=False);pd.DataFrame(coefs).to_csv(O/"coefficients.csv",index=False)
    (O/"decision.json").write_text(json.dumps(dict(release_modified=False,primary="combined joint held-out region and genus; static unchanged; residual fog opportunity vs static, weather and matched shuffle",year_sensitivity="train on pooled predictors, score separate annual predictors with same fit and same static occurrences (NOT temporal holdout of occurrence)",strata=753,regions=251,limitation="three weighted altitude strata; max-minus-mean not measured subgrid microhabitat; wetness modeled proxy, not direct hydration or photosynthesis; no calibration of observed meteorological fog."),indent=2))
if __name__=="__main__":main()
