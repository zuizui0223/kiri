"""Station-level beta-binomial correction for archived Kiri stack scores."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
from scipy.special import expit,logit,betaln,digamma
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import spearmanr,betabinom
from sklearn.preprocessing import StandardScaler


def fit(X,base,y,n,bb=True):
    def objective(theta):
        b=theta[:-1]
        phi=np.exp(theta[-1])
        eta=base+X@b
        mu=expit(eta)
        if bb:
            a,c=mu*phi,(1-mu)*phi
            ll=betaln(y+a,n-y+c)-betaln(a,c)
            da=digamma(y+a)-digamma(a)
            dc=digamma(n-y+c)-digamma(c)
            grad=(da-dc)*phi*mu*(1-mu)
            dp=(da*a+dc*c+phi*(digamma(phi)-digamma(n+phi))).sum()
        else:
            ll=(y*eta-n*np.logaddexp(0,eta))
            grad=(y-n*mu)
            dp=0
        return -ll.sum()+.5*np.dot(b[1:],b[1:]),np.r_[-X.T@grad+np.r_[0,b[1:]],-dp]
    start=np.r_[np.zeros(X.shape[1]),np.log(100.)]
    from scipy.optimize._numdiff import approx_derivative
    np.testing.assert_allclose(approx_derivative(lambda t:objective(t)[0],start),objective(start)[1],atol=.005,rtol=.001)
    opt=minimize(objective,start,jac=True,method="L-BFGS-B",
                 bounds=[(-8,8)]*X.shape[1]+[(-3,12)],options=dict(maxiter=1500,ftol=1e-12))
    assert opt.success,opt.message
    return opt.x[:-1],float(np.exp(opt.x[-1]))


def estimate(src,test,cols):
    z=StandardScaler().fit(src[cols])
    train=z.transform(src[cols])
    x=z.transform(test[cols])
    info={}
    for label,ii in {"all":list(range(15)),"terrain":[0,1,9,10,11,12,13,14],"weather":list(range(2,9))}.items():
        tree=cKDTree(train[:,ii])
        ref=tree.query(train[:,ii],k=6)[0][:,-1]
        threshold=float(np.quantile(ref,.95))
        test["dist_"+label]=tree.query(x[:,ii],k=5)[0][:,-1]/threshold
        info[label]=threshold
    for name,indices,bb in [("bb0",[],True),("bin",list(range(15)),False),("bb",list(range(15)),True)]:
        def design(t):
            return np.column_stack([np.ones(len(t)),t[:,indices].clip(-3,3)*.2])
        b,phi=fit(design(train),logit(src.base.to_numpy()),src.events.to_numpy(),src.known.to_numpy(),bb)
        shift=design(x)@b
        test[name]=expit(logit(test.base)+np.clip(shift,-2,2))
        info[name]=dict(coef=b.tolist(),phi=phi if bb else None)
    test["guard"]=np.where(test.dist_all>1,test.base,test.bb)
    n=test.known.to_numpy().astype(int)
    a=phi*test.bb.to_numpy()
    lo,hi=betabinom.interval(.95,n,a,phi-a)
    assert np.isfinite(lo+hi).all()
    test["inside"]=(test.events>=lo)&(test.events<=hi)
    test["span"]=(hi-lo)/n
    return info


def summary(g):
    b,u=pd.factorize(g.transfer_block)
    draws=np.random.default_rng(389).multinomial(len(u),np.full(len(u),1/len(u)),size=2000)
    r=dict(n=len(g),far=int((g.dist_all>1).sum()),coverage=float(g.inside.mean()),span=float(g.span.mean()),metrics={},gains={})
    dist={}
    for k in ["physical","base","annual_neural","bb0","bin","bb","guard"]:
        e=(g[k]-g.rate).to_numpy()
        r["metrics"][k]=[float(np.sqrt(np.mean(e**2))),float(np.mean(abs(e))),float(e.mean())]
        dist[k]=np.sqrt((draws@np.bincount(b,weights=e**2))/(draws@np.bincount(b)))
    for k in ["base","annual_neural","bb0","bin"]:
        r["gains"][k]=np.quantile(dist[k]-dist["bb"],[.025,.975]).tolist()
    r["rho"]={k:[float(spearmanr(abs(g[k]-g.rate),g[c]).statistic) for c in
                  ["dist_all","dist_terrain","dist_weather","coverage"]] for k in ["base","annual_neural","bb"]}
    r["influence"]={}
    for k in ["annual_neural","bb"]:
        e=(g[k]-g.rate)**2
        j=e.idxmax()
        r["influence"][k]=[str(g.loc[j,"STATION"]),float(e.max()/e.sum()),float(g.loc[j,"dist_all"]),float(g.loc[j,"rate"]),float(g.loc[j,k])]
    return r


def main(regime):
    root=Path("report")
    root.mkdir(exist_ok=True)
    f=pd.read_csv("input/frozen.csv",dtype={"STATION":str})
    assert f.columns[1]=="ELEVATION" and f.columns[15]=="rough45"
    cols=list(f.columns[1:16])
    f=f[cols+[c for c in f if c not in cols]]
    f["source"]=f.panel.map(dict(source="regional",regional="regionaltest",outside="globaltest",extra="globaltrain"))
    refs=pd.concat([pd.read_csv(f"annual/ref{i}.csv",dtype={"STATION":str}) for i in range(8)],ignore_index=True)
    refs.to_csv(root/"ledger.csv",index=False)
    for step in [3,1]:
        ref=refs[(refs.regime==regime)&(refs.step==step)].copy()
        d=f.merge(ref,on=["source","STATION"],how="left",validate="one_to_one")
        d["rate"]=d.events/d.known
        stats={}
        for key,g in d.groupby("panel"):
            stats[key]=[len(g),int(g.status.eq("ok").sum()),int(g.mismatch.gt(0).sum()),int(g.eligible.eq(True).sum())]
        print("COVER",step,json.dumps(stats),flush=True)
        d=d[d.eligible.eq(True)].copy()
        src=d[d.role=="source"]
        test=d[d.role=="test"].copy()
        if len(src)<10 or not len(test):continue
        assert not set(src.STATION)&set(test.STATION)
        prior=pd.read_csv(f"prior/sites{step}.csv",dtype={"STATION":str})
        test=test.merge(prior[["STATION","base","rate","annual_neural"]],on="STATION",validate="one_to_one",suffixes=("","_old"))
        assert len(test)==len(prior)
        for k in ["base","rate"]:np.testing.assert_allclose(test[k],test[k+"_old"])
        test["coverage"]=test.known/test.total
        r={"fit":estimate(src,test,cols)}
        test.to_csv(root/f"test{step}.csv",index=False)
        for panel,g in test.groupby("panel"):
            r[panel]=summary(g)
        print("RESULT",step,json.dumps(r,allow_nan=False,separators=(",",":")))
        (root/f"result{step}.json").write_text(json.dumps(r,indent=2,allow_nan=False))


if __name__=="__main__":
    main(sys.argv[1])
