"""RF42: fixed v1.2 camera marginal; temporal smoothing and transition loss.
Outcome is fractional slope obscuration. No full sequence / night validation.
"""
from pathlib import Path
import json
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from rf40b2_camera_timing import balance,group_design
O=Path("rf42");O.mkdir(exist_ok=True)
def pairs(F):
    # Row positions in canonical F, adjacent photographed 3h only.
    d=F.reset_index().sort_values(["cam","h","t0"])
    t=pd.to_datetime(d.t0);group=d[["cam","h"]].astype(str).agg(":".join,axis=1)
    right=(group.eq(group.shift())&t.diff().eq(pd.Timedelta(hours=3))).to_numpy()
    i=np.flatnonzero(right);a=d["index"].to_numpy()[i-1];b=d["index"].to_numpy()[i]
    assert np.all(F.region.to_numpy()[a]==F.region.to_numpy()[b])
    return a,b
def smoothed(X,a,b):
    out=X.copy();s=np.zeros_like(X);n=np.zeros(len(X))
    np.add.at(s,a,X[b]);np.add.at(s,b,X[a]);np.add.at(n,a,1);np.add.at(n,b,1)
    keep=n>0;out[keep]=.5*X[keep]+.5*s[keep]/n[keep,None]
    return out
def derivative(X,z,g):
    d=z*(1-z);ng=int(g.max())+1;den=np.bincount(g,weights=d,minlength=ng)
    sx=np.column_stack([np.bincount(g,weights=d*X[:,i],minlength=ng)/den for i in range(X.shape[1])])
    return X-sx[g]
def score():
    F=pd.read_csv("prev/predictions.csv.gz").sort_values(["region","cam","h","hr","t0"]).reset_index(drop=True)
    assert len(F)==71030
    X,b,g,n=group_design(F);Y=F.seen.to_numpy();region=F.region.to_numpy()
    left,right=pairs(F);S=smoothed(X,left,right)
    assert len(left)==44303
    gc=F[["region","cam","h","hr"]].drop_duplicates().groupby("region").size()
    w=1/n[g]/F.region.map(gc).to_numpy()
    # Equal total weight per region for transitions; no region can dominate.
    pr=region[right];counts=pd.Series(pr).value_counts();pw=1/pd.Series(pr).map(counts).to_numpy()
    pred={"v12":F.baseline.to_numpy(),"rf40b2":F.cloud_humidity_rain.to_numpy()}
    arms={"current_ce":(X,0.),"current_transition":(X,2.),"smooth_ce":(S,0.),"smooth_transition":(S,2.)}
    for a in arms:pred[a]=np.full(len(F),np.nan)
    coef=[]
    for held in sorted(set(region)):
        te=region==held;tr=~te;ids,gg=np.unique(g[tr],return_inverse=True);bb=b[ids];nn=np.bincount(gg)
        assert not set(g[tr])&set(g[te])
        wi=w[tr];wi/=wi.sum();yy=Y[tr]
        ind=np.full(len(F),-1,int);ind[np.flatnonzero(tr)]=np.arange(tr.sum())
        m=pr!=held;aa=ind[left[m]];zz=ind[right[m]];assert (aa>=0).all() and (zz>=0).all()
        pi=pw[m];pi/=pi.sum();dy=yy[zz]-yy[aa]
        for name,(features,lam) in arms.items():
            xx=features[tr]
            def objective(v):
                q=balance(xx@v,bb,gg,nn);p=np.clip(q,1e-14,1-1e-14)
                ce=-(yy*np.log(p)+(1-yy)*np.log1p(-p));Xc=derivative(xx,q,gg)
                value=wi@ce+.005*np.sum(v*v);grad=(wi*(q-yy))@Xc+.01*v
                if lam:
                    delta=q[zz]-q[aa]-dy;dq=q[:,None]*(1-q[:,None])*Xc
                    value+=lam*(pi@(delta**2));grad+=2*lam*(pi*delta)@(dq[zz]-dq[aa])
                return value,grad
            opt=minimize(objective,np.ones(3),jac=True,method="L-BFGS-B",bounds=[(0,6)]*3,options={"maxiter":200,"ftol":1e-9,"gtol":1e-6})
            assert opt.success,(held,name,opt.message)
            q=balance(features@opt.x,b,g,n);pred[name][te]=q[te]
            for j,v in enumerate(opt.x):coef.append(dict(held=held,arm=name,feature=["cloud","humidity","sampled_rain"][j],coef=v))
        print("RF42",held,flush=True)
    rows=[]
    for name,q in pred.items():
        assert np.isfinite(q).all() and np.max(abs(np.bincount(g,weights=q,minlength=len(b))/n-b))<1e-6
        F[name]=q
        for reg in sorted(set(region)):
            k=region==reg;ww=w[k];ww/=ww.sum();m=pr==reg
            dd=q[right[m]]-q[left[m]];dy=Y[right[m]]-Y[left[m]];big=abs(dy)>=.1
            rows.append(dict(region=reg,arm=name,rows=int(k.sum()),pairs=int(m.sum()),mse=ww@((q[k]-Y[k])**2),mae=ww@abs(q[k]-Y[k]),change_mse=np.mean((dd-dy)**2),change_mae=np.mean(abs(dd-dy)),direction_agree=np.mean(np.sign(dd[big])==np.sign(dy[big])) if big.any() else np.nan))
    R=pd.DataFrame(rows);R.to_csv(O/"region_scores.csv",index=False)
    A=R.groupby("arm")[["mse","mae","change_mse","change_mae","direction_agree"]].mean().reset_index()
    rng=np.random.default_rng(42);base=R[R.arm=="rf40b2"].set_index("region")
    for name,q in R.groupby("arm"):
        for metric in ["mse","change_mse"]:
            d=q.set_index("region")[metric]-base[metric];s=d.to_numpy()[rng.integers(0,len(d),(2000,len(d)))].mean(1)
            A.loc[A.arm==name,[f"d_{metric}",f"{metric}_lo",f"{metric}_hi",f"{metric}_improved"]]=[d.mean(),*np.quantile(s,[.025,.975]),(d<0).sum()]
    A.to_csv(O/"aggregate.csv",index=False);pd.DataFrame(coef).to_csv(O/"coefficients.csv",index=False)
    # Include only already public camera IDs, not new location data.
    F[["cam","h","hr","t0","region","site","seen",*pred]].to_csv(O/"predictions.csv.gz",index=False)
    (O/"decision.json").write_text(json.dumps(dict(product_modified=False,rows=len(F),pairs=len(left),regions=len(set(region)),primary="current_transition and smooth_transition vs previous model, leave region entirely out; equal level marginals",limits="same camera records as RF40B2, no independent replication; adjacent 3h daylight observations only; symmetric smoothing uses next weather for retrospective estimation, not real-time forecast; no uninterrupted duration or night proof; fixed penalty 2, not tuned to holdouts"),indent=2))
    print(A.round(6).to_string(index=False),flush=True)
if __name__=="__main__":score()
