"""Out-of-fold response contrasts at fixed moisture or wind, with annual errors removed."""
from pathlib import Path
import numpy as np,pandas as pd,json
out=Path("out")
out.mkdir(exist_ok=True)
res={}
for f in sorted(Path("data").glob("*.npz")):
    s=pd.read_csv(f.with_suffix(".csv.gz"))
    z=np.load(f)
    w=z["mass"]
    y=z["truth"]
    def contrasts(q,groups):
        pred=[]
        obs=[]
        weights=[]
        for cols in groups:
            ww=w[:,cols]
            denom=ww.sum(axis=1,keepdims=True).clip(min=1e-10)
            def residual(a):
                v=a[:,cols]
                return v-(ww*v).sum(1,keepdims=True)/denom
            pred.append(residual(q))
            obs.append(residual(y))
            weights.append(ww)
        x,t,u=[np.hstack(g) for g in (pred,obs,weights)]
        var=(u*t*t).sum()
        cov=(u*t*x).sum()
        fit=(u*x*x).sum()
        return [cov/np.sqrt(max(1e-20,var*fit)),100*(2*cov-fit)/var, np.sqrt(fit/u.sum())]
    r={}
    for name in ["joint","wind","moisture","regime_ridge","reverse","swap"]:
        a=pd.DataFrame(z[name].astype(float))
        q=(a-a.groupby(s.cell).transform("mean")).values
        np.testing.assert_allclose(s[name],(q*w).sum(1),atol=.0001)
        r[name]=[contrasts(q,[[0,2,4,6],[1,3,5,7]]),contrasts(q,[[j,j+1] for j in range(0,10,2)])]
    d=s.assign(delta=(s.joint-s.obs).abs()-(s.static-s.obs).abs()).groupby("cell").delta.mean()
    r["cells"]=[len(d),int((d<0).sum()),float(d.mean())]
    res[f.stem]=r
    print("RESULT",f.stem,json.dumps(r,separators=(",",":"),allow_nan=False))
assert len(res)==8
(out/"contrasts.json").write_text(json.dumps(res,indent=2))
