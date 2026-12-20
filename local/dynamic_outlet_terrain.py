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
# Resolution and distances match the previous terrain budget.
s=pd.read_csv("frozen/sites.csv")
bearing=np.deg2rad(np.arange(0,360,5))
dist=np.arange(270,5041,90)
X=dist[None,:]*np.sin(bearing[:,None])
Y=dist[None,:]*np.cos(bearing[:,None])
v=np.arange(-3,4)*90
CX,CY=np.meshgrid(v,v);core=np.hypot(CX,CY)<=270
rows=[]
for r in s.itertuples():
    a=elev(r.LONGITUDE+X/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+Y/111320)
    c=elev(r.LONGITUDE+CX[core]/(111320*np.cos(np.radians(r.LATITUDE))),r.LATITUDE+CY[core]/111320)
    valid=np.isfinite(a)&(a>-500)
    assert valid.mean()>=.95 and np.isfinite(c).all(),(r.station,valid.mean())
    floor=np.median(c)
    # Missing rays are blocked, never classified as open.
    a=np.where(valid,a,np.inf)
    for radius in [1980,4950]:
        h=a[:,dist<=radius]
        k=np.argmax(h,axis=1)
        crest=h[np.arange(len(bearing)),k]
        # Each ray represents an angular corridor. Width at the controlling crest
        # approximates the available outlet width, with overlapping cross-sections
        # capped when combined in the ventilation index.
        width=dist[k]*np.deg2rad(5)
        for j,b in enumerate(bearing):
            rows.append([r.station,radius,np.rad2deg(b),floor,crest[j],max(0,crest[j]-floor),width[j],dist[k[j]],valid.mean()])
pd.DataFrame(rows,columns="station radius bearing floor crest sill width crest_distance coverage".split()).to_csv(out/"outlets.csv",index=False)
