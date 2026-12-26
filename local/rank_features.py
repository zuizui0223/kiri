import sys,numpy as np,pandas as pd
from pathlib import Path
from functools import lru_cache
panel=sys.argv[1]
loc=pd.read_csv(f"local/{panel}_results/sites.csv")[["station","LATITUDE","LONGITUDE","ELEVATION","NAME"]].drop_duplicates()
missing=set()
@lru_cache(None)
def tile(i,j):
    file=Path(f"frozen/tile{i}_{j}.npz")
    if not file.exists():
        tiles=pd.read_csv("terrain/tiles.csv")
        assert len(tiles[(tiles.lat==i)&(tiles.lon==j)&(~tiles.present)])==1,(i,j)
        missing.add((i,j))
        return np.zeros((1,1)),None
    with np.load(file) as s:return s["data"],s["inv"]
def relief(X,Y,U,V):
    # Actual distance bounded by 1 h travel.
    D=np.minimum(10000,np.hypot(U,V)*3600)
    dx=-U/np.maximum(.001,np.hypot(U,V))*D/(111320*np.cos(np.radians(Y)))
    dy=-V/np.maximum(.001,np.hypot(U,V))*D/111320
    frac=np.linspace(0,1,115)
    x=X[:,None]+dx[:,None]*frac
    y=Y[:,None]+dy[:,None]*frac
    a=np.zeros_like(x)
    for key in np.unique(y.astype(int)*1000+x.astype(int)):
        i,j=divmod(int(key),1000)
        sel=(y.astype(int)==i)&(x.astype(int)==j)
        arr,inv=tile(i,j)
        if inv is None:continue
        col=inv[0]*x[sel]+inv[1]*y[sel]+inv[2]
        row=inv[3]*x[sel]+inv[4]*y[sel]+inv[5]
        a[sel]=arr[np.clip(row.astype(int),0,arr.shape[0]-1),np.clip(col.astype(int),0,arr.shape[1]-1)]
    assert np.isfinite(a).all() and a.min()>-500
    return X+dx,Y+dy,D,a
def interp(rows,z):
    return np.array([[np.interp(h,r[0],v) for v in r] for r,h in zip(rows,z)]).T

angles=np.arange(0,360,5)*np.pi/180
x=np.repeat(loc.LONGITUDE.values,len(angles))
y=np.repeat(loc.LATITUDE.values,len(angles))
ray=relief(x,y,np.tile(4*np.sin(angles),len(loc)),np.tile(4*np.cos(angles),len(loc)))[3].reshape(len(loc),-1)
loc["relief10"]=ray.max(1)-ray.min(1)
loc.to_csv("locations.csv",index=False)
frames=[]
for part in range(20):
    with np.load(f"met/met{part}.npz") as m:
        times=pd.DatetimeIndex(m["times"])
        air,surf=m["air"],m["surface"]
        points={tuple(p):i for i,p in enumerate(m["pts"])}
    d=loc.merge(pd.DataFrame(dict(utc=times)),how="cross")
    t=times.get_indexer(d.utc)
    def at(X,Y,arr):
        i,j=(4*Y).astype(int),(4*X).astype(int)
        r=0.
        for di in [0,1]:
            for dj in [0,1]:
                pos=np.array([points[p] for p in zip(i+di,j+dj)])
                wt=(1-abs(4*Y-i-di))*(1-abs(4*X-j-dj))
                vals=arr[t,:,pos]
                r=r+wt.reshape((-1,)+(1,)*(vals.ndim-1))*vals
        return r
    X,Y=d.LONGITUDE.values,d.LATITUDE.values

    vals=at(X,Y,air)[:,:,::-1]
    H=d.ELEVATION.values+2
    u,v=interp(vals,H)[5:7]
    xx,yy,dist,ridge=relief(X,Y,u,v)
    d["rise"]=(ridge[:,0]-ridge[:,-1])/500
    d["barrier"]=(ridge.max(1)-ridge[:,0])/500
    assert vals.shape==(len(d),7,38)
    z,c,l,temp=vals[:,:4].transpose(1,0,2)
    assert np.all(np.diff(z,axis=1)>0)
    # Positive temperature rise from lowest model level within 500 m.
    d["inv"]=np.maximum(0,np.where(z-z[:,[0]]<=500,temp-temp[:,[0]],-np.inf).max(1))
    # First cloudy model level, not an observed cloud base.
    cloudy=(c>=.1)&(l>=1e-6)
    cb=np.where(cloudy,z,np.inf).min(1)
    d["base"]=cb
    d["contact"]=np.exp(-np.abs(cb-H)/200)
    d["below_inv"]=d.inv*d.contact
    frames.append(d[["station","utc","rise","barrier","inv","base","contact","below_inv"]])
    print(part,flush=True)
assert not missing
a=pd.concat(frames,ignore_index=True)
assert len(a)==1462*len(loc) and not a.duplicated(["station","utc"]).any()
a.to_csv("features.csv.gz",index=False)
