"""Matched linear fusion reference with held-out target year."""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd

from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler


out=Path("out")
out.mkdir(exist_ok=True)
d=pd.read_csv("data/sites.csv.gz")
v=np.load("data/inputs.npz")
X,img,inv=v["X"],v["img"],v["inv"]
assert np.array_equal(v["pid"],d.pid.values)
def metrics(t,m):
    a=t[m].values
    b=t.obs.values
    ranks=[]
    for _,g in t.groupby("cell"):
        h=g.elev.values
        i,j=np.where(np.triu(abs(h[:,None]-h)<=50,1))
        x=g[m].values
        y=g.obs.values
        diff=np.round(y[i]-y[j],8)
        valid=diff!=0
        if valid.any():ranks.append(.5+.5*np.mean(np.sign((x[i]-x[j])[valid])*np.sign(diff[valid])))
    return [float(np.mean(abs(a-b))),float(np.sqrt(np.mean((a-b)**2))),float(spearmanr(a,b).statistic) if a.std()>0 else 0.,float(np.mean(ranks))]

def evaluate(t,coef,f,y,w,ids):
    s=pd.DataFrame(coef.astype(float))
    c=(s-s.groupby(t.cell).transform("mean")).values
    pred=np.empty_like(y)
    for ci in np.unique(ids):
        j=np.flatnonzero(ids==ci)
        pred[j]=c[j]@f[ci].T
    t["prediction"]=pred@w
    return metrics(t,"prediction")+[float(np.sqrt(((pred-y)**2@w).mean())),float(np.mean((2*pred*y-pred**2)@w))]

# Exact Kronecker ridge system accumulated over cell blocks.
def linear(x,b,G,H,groups):
    x=np.column_stack([x,np.ones(len(x))])
    b=np.column_stack([b,np.ones(len(b))])
    cells=np.unique(groups)
    xx=np.stack([x[groups==ci].T@x[groups==ci] for ci in cells])
    k=H.shape[1]
    dim=x.shape[1]*k
    gram=(xx.reshape(len(cells),-1).T@G[cells].reshape(len(cells),-1)).reshape(x.shape[1],x.shape[1],k,k)
    gram=gram.transpose(0,2,1,3).reshape(dim,dim)
    gram.flat[::dim+1]+=100
    return b@np.linalg.solve(gram,(x.T@H).ravel()).reshape(x.shape[1],k)
res={}
for box in range(4):
    te=d.box.values==box
    tr=~te
    ax=(0,2,3)
    q=(img-img[tr].mean(axis=ax,keepdims=True))/img[tr].std(axis=ax,keepdims=True).clip(min=1e-6)
    xx=StandardScaler().fit(X[tr]).transform(X)
    for yr in [2023,2024]:
        a=np.load(f"data/{4047-yr}.npz")
        b=np.load(f"data/{yr}.npz")
        t=d.loc[te,["cell","elev","pid"]].reset_index(drop=True)
        t["obs"]=d.loc[te,str(yr)].values
        r={}
        for mode,k in [("linear",8),("linear_no_sat",4)]:
            x=np.column_stack([xx,q[:,:k].reshape(len(d),-1)])
            co=linear(x[tr],x[te],a["G"],a["H"][tr],inv[tr])
            r[mode]=evaluate(t,co,b["f"],b["y"][te],b["w"],inv[te])
            t[mode]=t.prediction
        key=f"{yr}_{box}"
        res[key]=r
        print("RESULT",key,json.dumps(r,separators=(",",":"),allow_nan=False),flush=True)
        t.to_csv(out/(key+".csv.gz"),index=False)
(out/"metrics.json").write_text(json.dumps(res,indent=2))
