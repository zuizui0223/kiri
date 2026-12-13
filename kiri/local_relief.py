"""Deterministic local topographic context from sampled DSM heights.
Relative position is not observed cold-air drainage or a fog retrieval."""
import numpy as np
RADII=(1000,3000,5000)
STEP=250
def offsets():
    x,y=np.meshgrid(np.arange(-5000,5001,STEP),np.arange(-5000,5001,STEP))
    r=np.hypot(x,y);ok=r<=5000
    return x[ok],y[ok],r[ok]
def summarize(z,r,center,min_coverage=.9):
    z=np.asarray(z,float);r=np.asarray(r,float)
    if z.shape!=r.shape:raise ValueError("shape mismatch")
    out={}
    for radius in RADII:
        q=(r>0)&(r<=radius);v=z[q];good=np.isfinite(v)
        coverage=float(good.mean())
        out[f"coverage_{radius}m"]=coverage
        out[f"n_{radius}m"]=int(good.sum())
        keys=("tpi","relief","percentile")
        if not np.isfinite(center) or coverage<min_coverage:
            out.update({f"{k}_{radius}m":np.nan for k in keys});continue
        w=v[good];lo,med,hi=np.quantile(w,[.1,.5,.9])
        out[f"tpi_{radius}m"]=float(center-med)
        out[f"relief_{radius}m"]=float(hi-lo)
        out[f"percentile_{radius}m"]=float(((w<center).sum()+.5*(w==center).sum())/len(w))
    return out
def concordance(da,y,tolerance=5.):
    """da=TPI_a-TPI_b, y=1 if A fog/0 if B fog; lower TPI preferred."""
    da,y=np.broadcast_arrays(np.asarray(da,float),np.asarray(y,float))
    if not np.isfinite(da+y).all() or not np.isin(y,[0,1]).all():raise ValueError("invalid pair")
    return np.where(abs(da)<=tolerance,.5,((da<0)==(y==1)).astype(float))
