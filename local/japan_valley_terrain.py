from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd
from scipy.ndimage import label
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
xy=np.arange(-1980,1981,90);X,Y=np.meshgrid(xy,xy);sel=np.hypot(X,Y)<=1980
k=len(xy)//2
for r in s.itertuples():
    h=elev(r.LONGITUDE+X/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y/111320)
    valid=sel&np.isfinite(h)&(h>-500)
    assert valid[k,k] and valid.sum()/sel.sum()>=.5,(r.station,valid.sum()/sel.sum())
    row=[r.station,h[k,k],valid.sum()/sel.sum()]
    for cap in [20,50,100]:
        H=h[k,k]+cap
        labels,n=label(valid & (h<H))
        mask=labels==labels[k,k]
        assert labels[k,k]>0
        volume=((H-h[mask]).sum()*8100)
        surface=mask.sum()*8100
        row.extend([volume,surface,np.clip(volume/surface,10,150),int(mask[0,:].any() or mask[-1,:].any() or mask[:,0].any() or mask[:,-1].any())])
    rows.append(row)
cols=["station","dem_center","terrain_coverage"]+[f"{x}{h}" for h in [20,50,100] for x in ["volume","area","H","open"]]
pd.DataFrame(rows,columns=cols).to_csv(out/"terrain.csv",index=False)
