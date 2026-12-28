"""Seasonal low cloud, unchanged V1.7 station protocol. Aggregate output only."""
import numpy as np,pandas as pd
from pathlib import Path
def stations():
    import synop_score as ss
    A = ss.coded("o/**/o_*.pkl"); H = ss.coded("o/**/hill.pkl"); D = pd.concat([A[A.h.isin([9, 12, 15])], H[H.h.isin([9, 12, 15])]], ignore_index=True).drop_duplicates(["STATION", "t"]); a = D.groupby(["STATION", "m", "h"]).L.agg(["size", "mean"]).reset_index(); a = a[a["size"] >= 30]; w = a.pivot_table(index="STATION", columns="h", values="mean"); c = a.groupby(["STATION", "h"]).size().unstack(); ok = (c[9] == 6) & (c[15] == 6); T = w[[9, 15]].mean(axis=1)[ok]; co = D.groupby("STATION").agg(lat=("LATITUDE", lambda v: float(pd.to_numeric(v).median())), lon=("LONGITUDE", lambda v: float(pd.to_numeric(v).median())), z=("ELEVATION", lambda v: float(pd.to_numeric(v).median()))); s = co.join(T.rename("T"), how="inner").reset_index(); s = ss.sample(s); s = s[s.warm.notna()].copy(); s["est"] = np.clip(s.warm + s.warm_high * (.570 + .107 * np.clip(s.z / 1000, 0, 2)), 0, 1); s["e"] = 100 * (s.est - s["T"]); s["pi"] = (s["T"] - s.warm) / s.warm_high; s["ky"] = s.lat.between(30, 34) & s.lon.between(129, 132.2); s["isl"] = s.lat < 30
    return s, a



def km(a, b): p = np.radians; return 6371 * np.hypot(p(a[:, None, 0] - b[None, :, 0]), p(a[:, None, 1] - b[None, :, 1]) * np.cos(p(a[:, None, 0])))
s,_=stations()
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
rows=[]
for test in ['40km','75km','100km','box']:
 mask=D>=int(test[:-2]) if test!='box' else (A[:,None]!=A)&(D>=40)
 G=mask*np.exp(-.5*(D/75)**2)
 for mode in ['fixed','refit']:
  # Refit elevation coefficients using only training stations in each partition.
  if mode=='fixed':F=np.broadcast_to(X@[.570,.107],G.shape)
  else:F=np.stack([X@np.linalg.lstsq(X[m],pi[m],rcond=None)[0] for m in mask])
  base=F.diagonal()
  resid=pi[None,:]-F
  def regional(w):return (w*resid).sum(1)/(1+w.sum(1))
  predictions={'no_region':base,'distance':base+regional(G)}
  for width in [500,250,1000]:
   W=G*np.exp(-.5*((z[:,None]-z)/width)**2)
   predictions['elev'+str(width)]=base+regional(W)
  predictions['blend']=base+.5*(regional(G)+regional(G*np.exp(-.5*((z[:,None]-z)/500)**2)))
  # Exploratory follow-up. Preserve the original correction below 400 m.
  ramp=np.clip((z-400)/600,0,1)
  predictions['taper']=base+regional(G)*(1-ramp)
  predictions['taper500']=predictions['distance']+ramp*(predictions['elev500']-predictions['distance'])
  errors={k:100*(np.clip(warm+h*p,0,1)-truth) for k,p in predictions.items()}
  for group,m in sets.items():
   bx,iv,c=np.unique(B[m],return_inverse=True,return_counts=True)
   ix=np.random.default_rng(170).integers(len(bx),size=(10000,len(bx)))
   for k,e in errors.items():
    v=e[m];delta=abs(v)-abs(errors['distance'][m])
    dif=np.bincount(iv,weights=delta)[ix].sum(1)/c[ix].sum(1)
    lo,hi=np.quantile(dif,[.025,.975])
    rows.append(dict(test=test,mode=mode,group=group,model=k,n=m.sum(),blocks=len(bx),mae=abs(v).mean(),bias=v.mean(),rmse=np.sqrt(np.mean(v*v)),delta=delta.mean(),lo=lo,hi=hi,wins=sum(delta< -1e-8),drop_best=(delta.sum()-delta.min())/(len(v)-1)))
r=pd.DataFrame(rows)
v=r.query("test=='40km' and mode=='fixed'")
print(v.pivot(index='group',columns='model',values='mae').round(4))
for group,expected in [('Japan',2.20),('hill',2.08),('Kyushu',2.05)]:
 val=v[(v.group==group)&(v.model=='distance')].mae.item()
 assert abs(val-expected)<.006,(group,val)
Path('out').mkdir(exist_ok=True)
r.to_csv('out/metrics.csv',index=False)
