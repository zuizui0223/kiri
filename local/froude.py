"""Independent mountain check. Use same-time upstream fields under steady winds."""
from parcel import es,move,mix,test
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.ndimage import map_coordinates
"""Backtrack in time-varying ERA5 10 m winds, sample GLO-90 along each path."""
from pathlib import Path
import pandas as pd
import numpy as np
import rasterio as rio
from global_land_mask import globe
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



def entrain(z,t,d,p,tau,ambient_t,ambient_w,height,rate):
    # kg/kg dry air. Hydrostatic pressure and dry-static-energy change, then saturation adjustment.
    vap=mix(np.minimum(t,d),p)
    start=vap.copy()
    liquid=np.zeros_like(t)
    lost=liquid.copy()
    formed=liquid.copy()
    maxliq=liquid.copy()
    retention=np.exp(-3600/(len(z)-1)/tau)
    exchange=np.zeros_like(t)
    altitude=np.zeros_like(t)
    for dz in np.diff(z,axis=0):
        p=p*np.exp(-9.80665*dz/(287.05*t))
        dry=t-9.80665/1004*dz
        altitude=altitude+dz
        # Dilute only with drier air. Bring it dry-adiabatically to the parcel level.
        fraction=(1-np.exp(-rate*np.maximum(dz,0)/1000))*(ambient_w<vap)
        dry=(1-fraction)*dry+fraction*(ambient_t+9.80665/1004*(height-altitude))
        exchange+=fraction*(vap+liquid-ambient_w)
        total=(1-fraction)*(vap+liquid)+fraction*ambient_w
        liquid=liquid*(1-fraction)
        # Solve l=max(0,total-ws(Tdry+L/cp*(l-l_old),p)).
        cold=dry-2490*liquid
        l=np.zeros_like(liquid)
        ix=total>mix(cold,p)
        if ix.any():
            c,pi,s=cold[ix],p[ix],total[ix]
            b=liquid[ix]
            for _ in range(5):
                temp=c+2490*b
                q=mix(temp,pi)
                slope=q*(1+q/.622)*17.67*243.5/(temp-29.65)**2
                b=np.clip(b-(b+q-s)/(1+2490*slope),0,s)
            l[ix]=b
        t=cold+2490*l
        vap=total-l
        formed+=np.maximum(l-liquid,0)
        lost+=l*(1-retention)
        liquid=l*retention
        maxliq=np.maximum(maxliq,liquid)
    assert np.allclose(start,vap+liquid+lost+exchange,atol=1e-10,rtol=0)
    assert (vap-mix(t,p)).max()<1e-7
    # Relative humidity below saturation. Retained liquid breaks saturated ties.
    score=100*p*(vap+liquid)/(.622+vap+liquid)/es(t)
    return score,1000*liquid,1000*exchange

def air(a,s):
    # Match the original hourly model-level heights with the new profiles.
    ans=np.full((len(a),3,38),np.nan)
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
    return scale,level

test()
out=Path('out')
out.mkdir(exist_ok=True)
rows=[]
sites=[]
models=["raw","parcel","blocked","mixed","both","weak","strong"]
for km in [10,5,30]:
 a=pd.read_csv(f"base/tracks{km}.csv",parse_dates=["utc"])
 s=str(km)
 f=np.linspace(1,0,int(np.ceil(km/.09))+1)
 X=a.lon.values+np.outer(f,a["dx"+s])
 Y=a.lat.values+np.outer(f,a["dy"+s])
 z=terrain(X.ravel(),Y.ravel()).reshape(X.shape)
 z[globe.is_ocean(Y,X)]=0
 assert np.isfinite(z).all() and z.min()>-100
 T,D=a["t"+s].values,a["d"+s].values
 p=101325*np.exp(-z[0]/8430)
 a["flat"]=np.minimum(100,100*es(D)/es(T))
 a["net"]=z[-1]-z[0]
 a["height"]=z[-1]
 a["vapor"]=1000*mix(np.minimum(T,D),p)
 tau=1800*3600*a.speed.to_numpy(dtype=np.float64)/(km*1000)
 assert np.isfinite([T,D,p,tau]).all() and tau.min()>0
 print(km,T.dtype,tau.dtype,T.min(),T.max())

 a["barrier"]=z.max(axis=0)-z[0]
 scale,level=air(a,s)
 limited=z-np.maximum(z-z[0],0)*(1-scale)
 assert np.all((limited.max(axis=0)-z[0])*a.N<=a.speed+1e-6)
 a["effective"]=limited[-1]-z[0]
 for name,path,rate in [("replay",z,0),("blocked",limited,0),("mixed",z,.5),("both",limited,.5),
                        ("weak",limited,.25),("strong",limited,1.)]:
  score,liq,removed=entrain(path,T,D,p,tau,a.airT.values,a.airW.values,level,rate)
  if name=="replay":
   print("replay",km,np.abs(score-a.parcel).max())
   assert np.allclose(score,a.parcel,atol=1e-5,rtol=0)
   continue
  a[name]=score
  a[name+"_liq"]=liq
  a[name+"_removed"]=removed
 assert np.all(a.both_removed>=0)
 a.to_csv(out/f"fr{km}.csv",index=False)
 for panel,stations in [("peaks",["Unzen","Aso"]),("five",list(a.station.unique()))]:
  for target in ["fog","low"]:
   b=a[a.station.isin(stations)].dropna(subset=[target])
   b=b[b.groupby("utc").station.transform("size")==len(stations)]
   if target=="fog" and panel=="peaks":assert len(b)==2484
   for year,g in [("all",b),*b.groupby(b.utc.dt.year)]:
    y=g[target].eq(1)
    n,p=(~y).sum(),y.sum()
    budget=((g.raw>=95)&~y).sum()
    for key in models:
     v=g[key]
     flag=v.ge(95)
     t=(flag&y).sum()
     fp=(flag&~y).sum()
     m=g.assign(hit=flag).groupby("station")[[target,"hit"]].mean()
     for st,row in m.iterrows():
      sites.append([km,panel,target,year,key,st,100*row[target],100*row.hit])
     rho=m.hit.rank().corr(m[target].rank()) if m.nunique().min()>1 else np.nan
     cut=v[~y].nlargest(budget+1).iloc[-1]
     rows.append(dict(km=km,panel=panel,target=target,year=year,model=key,N=len(y),pos=p,tp=t,fp=fp,
       AP=average_precision_score(y,v),AUC=roc_auc_score(y,v),BA=(t/p+1-fp/n)/2,
       rho=rho,mae=100*(m.hit-m[target]).abs().mean(),btp=((v>cut)&y).sum(),bfp=((v>cut)&~y).sum(),
       aso=100*m.loc["Aso","hit"],unzen=100*m.loc["Unzen","hit"]))
r=pd.DataFrame(rows)
print(r.query("year=='all' and target=='fog'").to_string(index=False))
r.to_csv(out/"scores.csv",index=False)
pd.DataFrame(sites,columns="km panel target year model station observed estimated".split()).to_csv(out/"sites.csv",index=False)
