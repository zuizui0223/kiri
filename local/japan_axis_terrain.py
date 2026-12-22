from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.ndimage import gaussian_filter
out=Path("out");out.mkdir(exist_ok=True)
@lru_cache(None)
def tile(i,j):
    p=Path(f"frozen/tile{i}_{j}.npz")
    if not p.exists():return None
    with np.load(p) as f:return f["data"],f["inv"].ravel()
def elev(x,y):
    a=np.full(x.shape,np.nan)
    for key in np.unique(np.floor(y).astype(int)*1000+np.floor(x).astype(int)):
        i,j=divmod(int(key),1000)
        sel=(np.floor(y)==i)&(np.floor(x)==j)
        t=tile(i,j)
        if t is None:continue
        data,inv=t
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=data[np.clip(np.floor(row).astype(int),0,data.shape[0]-1),np.clip(np.floor(col).astype(int),0,data.shape[1]-1)]
    return a
s=pd.read_csv("frozen/sites.csv")
rows=[]
for r in s.itertuples():
    for radius in [1980,4950]:
        xy=np.arange(-radius,radius+1,90)
        X,Y=np.meshgrid(xy,xy);D=np.hypot(X,Y);sel=D<=radius
        X,Y,D=X[sel],Y[sel],D[sel]
        h=elev(r.LONGITUDE+X/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y/111320)
        good=np.isfinite(h)&(h>-500)
        assert good.mean()>=.95 and good[D<=270].all()
        base=np.median(h[D<=270]);h=h[good];X=X[good];Y=Y[good]
        w=np.exp(-np.maximum(h-base,0)/50)
        v=np.stack([X,Y],axis=1);cov=(v.T*w)@v/w.sum()
        eig,vec=np.linalg.eigh(cov);a=vec[:,-1]
        if a[1]<0:a=-a
        rows.append([r.station,radius,a[0],a[1],eig[-1]/eig[0],base])
pd.DataFrame(rows,columns="station radius ax ay anisotropy dem_base".split()).to_csv(out/"axes.csv",index=False)
