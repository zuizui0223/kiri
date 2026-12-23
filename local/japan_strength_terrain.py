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
    xy=np.arange(-15000,15001,270);X,Y=np.meshgrid(xy,xy);sel=np.hypot(X,Y)<=15000
    h=elev(r.LONGITUDE+X[sel]/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y[sel]/111320)
    valid=np.isfinite(h)&(h>-500)
    assert valid.mean()>=.5,(r.station,valid.mean())
    rows.append([r.station,max(0,np.quantile(h[valid],.75)-r.ELEVATION),valid.mean()])
pd.DataFrame(rows,columns=["station","dep15","coverage"]).to_csv(out/"basin.csv",index=False)
