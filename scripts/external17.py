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

# Assign to a single massif neighbourhood without reference to cloud outcomes.
centres=dict(Daisetsu=(43.66,142.86),Hidaka=(42.72,142.68),Yotei=(42.83,140.81),Hakkoda=(40.66,140.88),Iwate=(39.85,141.0),Zao=(38.14,140.44),Bandai=(37.60,140.07),Nikko=(36.8,139.49),Tanzawa=(35.47,139.16),Akaishi=(35.67,138.24),Hida=(36.29,137.65),Hakusan=(36.15,136.77),Ibuki=(35.42,136.41),Omine=(34.17,135.91),Daisen=(35.37,133.55),ChugokuWest=(34.6,132.15),Ishizuchi=(33.77,133.12),Tsurugi=(33.85,134.09),Kuju=(33.08,131.24),Kirishima=(31.93,130.86),Yakushima=(30.34,130.5))
t=pd.read_csv('airport/meta.csv')
Q=t[['lat','lon']].to_numpy()
t['near']=km(Q,P).min(1)
d=km(Q,np.array(list(centres.values())))
t['massif']=np.where(d.min(1)<=125,np.array(list(centres))[d.argmin(1)],'outside')
t['radius']=d.min(1)
t=t[t.near>5].copy()
Q=t[['lat','lon']].to_numpy()
n=len(P)
P=np.vstack([P,Q])
L=[];H=[]
with rio.open("z17/kiri_slope_cloud_500m.tif") as ds:
 def sample(x):
  return np.array([np.nanmean(x[i-1:i+2,j-1:j+2]) if 1<=i<x.shape[0]-1 and 1<=j<x.shape[1]-1 and np.isfinite(x[i-1:i+2,j-1:j+2]).sum()>=4 else np.nan for i,j in (ds.index(lon,lat) for lat,lon in P)])
 for k,label in enumerate(['0800','1030','1200','1500']):
  L.append(sample(ds.read(ds.descriptions.index('warm_'+label)+1,masked=True).astype(float).filled(np.nan)*1e-4))
  x=np.full(ds.shape,np.nan,'f4')
  x[q["i"],q["j"]]=np.mean(np.where(C[2,:,k]>=10,C[1,:,k]/np.maximum(1,C[2,:,k]),np.nan),axis=0)
  H.append(sample(x))
mix=lambda l:np.column_stack([.6*l[0]+.4*l[1],l[3]])
l,hh=mix(L),mix(H)

with rio.open('z17/kiri_slope_cloud_500m_total_estimate.tif') as ds:
 t['v17']=sample(ds.read(ds.descriptions.index('total_low_cloud_estimate')+1,masked=True).astype(float).filled(np.nan)*1e-4)[n:]
assert np.isfinite(l[:n]+hh[:n]).all()
X=np.vstack([X,np.c_[np.ones(len(t)),np.clip(t.elev.values/1000,0,2)]])
D=km(P,P[:n])
G=np.exp(-.5*(D/75)**2)*(D>=40)
ky=sets['Kyushu']
pred=[];offset=[];matched=[]
with rio.open("z17/kiri_slope_cloud_500m.tif") as ds:
 sw,sh=[sample(ds.read(ds.descriptions.index(b)+1,masked=True).astype(float).filled(np.nan)*1e-4) for b in ("warm","warm_high")]
for i in range(n,len(P)):
 m=D[i]>=40
 f=X@np.linalg.lstsq(X[:n][m],pi[m],rcond=None)[0]
 g=G[:,m]/(1+G[:,m].sum(1,keepdims=True))
 share=f+g@(pi-f[:n])[m]
 base=l+hh*share[:,None]
 tr=m&~ky
 adj=np.median((obs[tr]-base[:n][tr])/hh[:n][tr],axis=0)
 r=(obs[m]-base[:n][m])/hh[:n][m]-adj
 pred.append(np.clip(base[i]+hh[i]*(adj+g[i]@r),0,1))
 matched.append(np.clip(sw[i]+sh[i]*share[i],0,1))
 offset.append((obs[tr]-truth[tr,None]).mean(0))
t[['matcham','matchpm']]=np.clip(np.array(matched)[:,None]+np.array(offset),0,1)
t[['am','pm']]=np.array(pred)
t[['refam','refpm']]=np.clip(t.v17.values[:,None]+np.array(offset),0,1)
t=t.dropna(subset=['am','pm','v17']).set_index('station')
print('available',len(t))
a=pd.read_csv('airport/data.csv.gz',dtype=str)
a=a[a.station.isin(t.index)].drop_duplicates(['station','valid'],keep='last').copy()
a['time']=pd.to_datetime(a.valid)
a['month']=a.time.dt.month
a['day']=a.time.dt.date
a['hour']=a.time.dt.hour+9
out=Path('out');out.mkdir(exist_ok=True)
rows=[];detail=[]

for label,cap,codes in [('primary',2000,[1.5,3.5,6,8]),('1500m',1500,[1.5,3.5,6,8]),('lower',2000,[1,3,5,8]),('upper',2000,[2,4,7,8])]:
 clear=a.metar.str.contains(r'\b(?:CAVOK|SKC|NCD|CLR|NSC)\b',na=False)
 v=np.where(clear,0.,np.nan)
 for i in range(1,5):
  c=a['skyc'+str(i)].map(dict(zip(['FEW','SCT','BKN','OVC'],codes)))
  height=pd.to_numeric(a['skyl'+str(i)],errors='coerce')*.3048
  v=np.fmax(v,np.where(c.notna()&height.notna(),np.where(height<=cap,c/8,0.),np.nan))
 a['y']=v
 pair=a.pivot(index=['station','month','day'],columns='hour',values='y')[[9,15]].dropna()
 g=pair.groupby(level=['station','month'])
 monthly=g.mean()[g.size()>=15]
 good=monthly.groupby(level='station').size()
 y=monthly.groupby(level='station').mean().loc[good==6]
 u=t.join(y,how='inner')
 assert len(u)>0
 if label=='primary':
  print('paired',len(u),u.massif.value_counts())
  u[['massif','near','radius','elev',9,15,'am','pm','v17','refam','refpm','matcham','matchpm']].to_csv(out/'sites.csv')
 for group,w in [('all',u),('far40',u[u.near>=40]),('hill',u[u.elev>=400]),('near75',u[u.radius<=75]),('ranked',u[(u.massif!='outside')&(u.groupby('massif').massif.transform('size')>=3)])]:
  if w.empty:continue
  y=w[[9,15]].to_numpy()
  for model,cols in [('V17',['v17','v17']),('offset',['refam','refpm']),('fixed',['am','pm']),('matched40',['matcham','matchpm'])]:
   p=w[cols].to_numpy()
   e=(p-y)*100
   R=[]
   for area,idx in w.groupby('massif').indices.items():
    if area=='outside' or len(idx)<3:continue
    def rho(a,b):return pd.Series(a).rank().corr(pd.Series(b).rank())
    r=[rho(p[idx,j],y[idx,j]) for j in [0,1]]+[rho(p[idx].mean(1),y[idx].mean(1))]
    R.append(r)
    if label=='primary' and group=='all':
     detail.append(dict(area=area,n=len(idx),model=model,mae=abs(e[idx]).mean(),am=r[0],pm=r[1],season=r[2]))
   R=np.array(R).reshape(-1,3)
   rows.append(dict(label=label,group=group,model=model,n=len(w),areas=len(R),mae=abs(e).mean(),am=abs(e[:,0]).mean(),pm=abs(e[:,1]).mean(),bias=e.mean(),season=abs(e.mean(1)).mean(),rho=R[:,:2].mean() if len(R) else np.nan,seasonrho=R[:,2].mean() if len(R) else np.nan))
pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
pd.DataFrame(detail).to_csv(out/'ranges.csv',index=False)
print(pd.DataFrame(rows).head(6))
