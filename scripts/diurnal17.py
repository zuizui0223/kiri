"""Seasonal low cloud, unchanged V1.7 station protocol. Aggregate output only."""
import numpy as np,pandas as pd
from pathlib import Path
def stations():
    import synop_score as ss
    A = ss.coded("o/**/o_*.pkl"); H = ss.coded("o/**/hill.pkl"); D = pd.concat([A[A.h.isin([9, 12, 15])], H[H.h.isin([9, 12, 15])]], ignore_index=True).drop_duplicates(["STATION", "t"]); a = D.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; w = a.pivot_table(index="STATION", columns="h", values="mean"); c = a.groupby(["STATION", "h"]).size().unstack(); ok = (c[9] == 6) & (c[15] == 6); T = w[[9, 15]].mean(axis=1)[ok]; co = D.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median()))); s = co.join(T.rename("T"), how="inner").reset_index(); s = ss.sample(s); s = s[s.warm.notna()].copy(); s["est"] = np.clip(s.warm + s.warm_high * (.570 + .107 * np.clip(s.z / 1000, 0, 2)), 0, 1); s["e"] = 100 * (s.est - s["T"]); s["pi"] = (s["T"] - s.warm) / s.warm_high; s["ky"] = s.lat.between(30, 34) & s.lon.between(129, 132.2); s["isl"] = s.lat < 30
    return s, a



def km(a, b): p = np.radians; return 6371 * np.hypot(p(a[:, None, 0] - b[None, :, 0]), p(a[:, None, 1] - b[None, :, 1]) * np.cos(p(a[:, None, 0])))
s,a=stations()
assert len(s)==144
P=s[['lat','lon']].values
D=km(P,P)
z=s.z.values
h=s.warm_high.values
warm=s.warm.values
truth=s['T'].values
pi=s.pi.values
X=np.c_[np.ones(len(z)),np.clip(z/1000,0,2)]
assert np.isfinite(pi).all()
B=np.floor(P).astype(int)@[1000,1]
A=s.area.to_numpy(dtype=str)
sets=dict(Japan=z==z,Kyushu=s.ky.values,hill=z>=400,high=z>=1000,middle=(z>=400)&(z<1000),low=z<400,Nansei=s.isl.values,other=(~s.ky&~s.isl).values)

import glob,rasterio as rio
q=np.load("p/px.npz")
files=sorted(glob.glob("cnt/**/c_*.npz",recursive=True))
assert len(files)==7
C=sum(np.load(f)['c'].astype('f4') for f in files)
obs=np.stack([a[a.h==hour].groupby("STATION")["mean"].mean().reindex(s.STATION).values for hour in (9,15)],1)
assert np.allclose(obs.mean(1),truth)
L=[];H=[]
with rio.open("z17/kiri_slope_cloud_500m.tif") as ds:
 def sample(x):
  return np.array([np.nanmean(x[i-1:i+2,j-1:j+2]) for i,j in (ds.index(lon,lat) for lat,lon in P)])
 for k,label in enumerate(['0800','1030','1200','1500']):
  L.append(sample(ds.read(ds.descriptions.index('warm_'+label)+1,masked=True).astype(float).filled(np.nan)*1e-4))
  x=np.full(ds.shape,np.nan,'f4')
  x[q["i"],q["j"]]=np.mean(np.where(C[2,:,k]>=10,C[1,:,k]/np.maximum(1,C[2,:,k]),np.nan),axis=0)
  H.append(sample(x))
mix=lambda l:np.column_stack([.6*l[0]+.4*l[1],l[3]])
l,hh=mix(L),mix(H)
assert np.isfinite(l+hh).all() and (hh>0).all()
ky=sets['Kyushu']
rows=[]
for test in ['40km','75km','100km','box']:
 valid=D>=int(test[:-2]) if test!='box' else (A[:,None]!=A)&(D>=40)
 G=np.exp(-.5*(D/75)**2)*valid
 for kind in ['distance','taper500']:
  W=G*np.exp(-.5*((z[:,None]-z)/500)**2)
  ramp=np.clip((z-400)/600,0,1)[:,None] if kind=='taper500' else 0.
  baseline=[];pred=[]
  for i,m in enumerate(valid):
   assert not m[i]
   f=X@np.linalg.lstsq(X[m],pi[m],rcond=None)[0]
   def weights(w):
    a=w[:,m]
    return a/(1+a.sum(1,keepdims=True))
   g=weights(G)*(1-ramp)+weights(W)*ramp
   share=f+g@(pi-f)[m]
   # Training residuals recomputed entirely inside each outer holdout.
   base=l+hh*share[:,None]
   tr=m&~ky
   adj=np.median((obs[tr]-base[tr])/hh[tr],axis=0)
   r=(obs[m]-base[m])/hh[m]-adj
   pred.append(np.clip(base[i]+hh[i]*(adj+g[i]@r),0,1))
   baseline.append(np.clip(warm[i]+h[i]*share[i],0,1)+(obs[tr]-truth[tr,None]).mean(0))
  p=np.array(pred);b=np.array(baseline)
  e=100*(p-obs);eb=100*(b-obs)
  for group,m in sets.items():
   d=(abs(e[m])-abs(eb[m])).mean(1)
   u,iv,n=np.unique(B[m],return_inverse=True,return_counts=True)
   draw=np.random.default_rng(170).integers(len(u),size=(10000,len(u)))
   lo,hi=np.quantile(np.bincount(iv,weights=d)[draw].sum(1)/n[draw].sum(1),[.025,.975])
   rows.append(dict(test=test,model=kind,group=group,n=m.sum(),baseline=abs(eb[m]).mean(),mae=abs(e[m]).mean(),delta=d.mean(),lo=lo,hi=hi,am=abs(e[m,0]).mean(),pm=abs(e[m,1]).mean(),corr=np.corrcoef((p[:,1]-p[:,0])[m],(obs[:,1]-obs[:,0])[m])[0,1]))
Path('out').mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv('out/diurnal.csv',index=False)
