"""Match upwind ERA5 profiles to the frozen parcel inputs."""
from pathlib import Path
import numpy as np
import pandas as pd
from global_land_mask import globe
import rasterio as rio
tiles={}

def terrain(x,y,ix=None,iy=None):
 if ix is None:ix,iy=np.floor(x).astype(int),np.floor(y).astype(int)
 z=np.zeros(x.shape)
 for i,j in set(zip(ix,iy)):
  take=(ix==i)&(iy==j)
  if (i,j) not in tiles:
   name=f'Copernicus_DSM_COG_30_N{j:02}_00_E{i:03}_00_DEM'
   import requests
   url=f'https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif'
   for k in range(4):
    r=requests.get(url,timeout=45)
    if r.ok or r.status_code==404:break
   if r.status_code==404:
     assert globe.is_ocean(y[take],x[take]).all(),name
     tiles[i,j]=None
   else:
    r.raise_for_status()
    with rio.MemoryFile(r.content) as m,m.open() as ds:tiles[i,j]=(ds.read(1),ds.transform)
  if tiles[i,j] is not None:
   a,tr=tiles[i,j]
   rr,cc=map(np.asarray,rio.transform.rowcol(tr,x[take],y[take]))
   di=(cc>=a.shape[1]).astype(int)-(cc<0).astype(int)
   dj=(rr<0).astype(int)-(rr>=a.shape[0]).astype(int)
   outside=(di!=0)|(dj!=0)
   values=np.zeros(len(rr))
   values[~outside]=a[rr[~outside],cc[~outside]]
   if outside.any():
    values[outside]=terrain(x[take][outside],y[take][outside],i+di[outside],j+dj[outside])
   z[take]=values
 return z




def air(a,s):
    # Match the original hourly model-level heights with the new profiles.
    ans=np.full((len(a),3,38),np.nan)
    bl=np.full(len(a),np.nan)
    for year,path in [(2008,"in"),(2013,"repeat")]:
        for part in range(8):
            with np.load(f"{path}/profile{part}.npz") as h,np.load(f"air/air{year}_{part}.npz") as met:
                assert all(np.array_equal(h[k],met[k]) for k in ["t","lat","lon","levels"])
                g=a[a.utc.isin(pd.DatetimeIndex(h["t"]))]
                t=h["t"].searchsorted(g.utc.to_numpy("datetime64[h]"))
                x=(g.lon.values+g["dx"+s].values-h["lon"][0])*4
                y=(g.lat.values+g["dy"+s].values-h["lat"][0])*4
                i,j=y.astype(int),x.astype(int)
                assert min(x.min(),y.min())>=0 and i.max()+1<len(h["lat"]) and j.max()+1<len(h["lon"])
                arr=np.concatenate([h["data"][:,:1],met["data"]],axis=1)
                b=np.zeros((len(g),3,38))
                for di in [0,1]:
                    for dj in [0,1]:
                        w=(1-np.abs(y-i-di))*(1-np.abs(x-j-dj))
                        b+=w[:,None,None]*arr[t,:,i+di,j+dj,::-1]
                ans[g.index]=b
                with np.load(f"{path}/surface{part}.npz") as surf:
                    assert np.array_equal(surf["t"],met["t"])
                    assert surf["fields"][4]=="boundary_layer_height"
                    bl[g.index]=sum((1-np.abs(y-i-di))*(1-np.abs(x-j-dj))*surf["v4"][t,i+di,j+dj]
                                    for di in [0,1] for dj in [0,1])
    z,t,q=ans.transpose(1,0,2)
    assert np.isfinite(ans).all() and np.all(np.diff(z,axis=1)>0)
    z=z-z[:,:1]
    def interp(v,h):
        assert (h<z[:,-1]).all()
        return np.array([np.interp(x,a,b) for x,a,b in zip(h,z,v)])
    # Approximate virtual potential temperature gradient including dry lapse rate.
    H=a.barrier.to_numpy()
    span=np.clip(H,300,1500)
    tv=t*(1+.61*q)
    N2=9.80665*((interp(tv,span)-tv[:,0])/span+9.80665/1004)/tv[:,0]
    N=np.sqrt(np.maximum(N2,0))
    scale=np.minimum(1.,a.speed.values/np.maximum(N*H,1e-9))
    # Free air 200 m above barrier, relative to the model's bottom level.
    level=H+200
    qa=interp(q,level)
    a["N"]=N
    a["scale"]=scale
    a["airT"]=interp(t,level)
    a["airW"]=qa/(1-qa)
    assert np.all(np.isfinite(bl)) and bl.min()>0
    a["blh"]=bl
    a["tv0"]=tv[:,0]
    a["gradient"]=(interp(tv,span)-tv[:,0])/span
    # Strongest positive 200 m temperature jump near boundary layer top.
    center=np.clip(bl,100,3000)
    jumps=[]
    for offset in (-200,-100,0,100,200):
        lower=np.maximum(0.,center+offset-100)
        jumps.append(interp(t,lower+200)-interp(t,lower))
    a["inversion"]=np.maximum(0.,np.max(jumps,axis=0))
    return scale,level


out=Path("out")
out.mkdir(exist_ok=True)
for km in [10,5,30]:
 a=pd.read_csv(f"base/fr{km}.csv",parse_dates=["utc"])
 s=str(km)
 f=np.linspace(1,0,int(np.ceil(km/.09))+1)
 X=a.lon.values+np.outer(f,a["dx"+s])
 Y=a.lat.values+np.outer(f,a["dy"+s])
 z=terrain(X.ravel(),Y.ravel()).reshape(X.shape)
 z[globe.is_ocean(Y,X)]=0
 assert np.isfinite(z).all() and z.min()>-100

 assert np.allclose(z[-1]-z[0],a.net,atol=.1)
 old=a.scale.copy()
 air(a,s)
 assert np.allclose(old,a.scale,atol=1e-6)
 print(km,a[["blh","gradient","inversion"]].describe())
 a.to_csv(out/f"state{km}.csv",index=False)
 np.savez_compressed(out/f"path{km}.npz",z=z)
