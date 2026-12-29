"""Topographic exposure and a continuous dry-run proxy for one water year."""
import pandas as pd,numpy as np
from pathlib import Path
from wetphysics import sat

def longest(mask):
 # Time in rows, sites in columns. Runs stop at both boundaries.
 t=np.arange(len(mask))[:,None]+1
 return (t-np.maximum.accumulate(np.where(mask,0,t),axis=0)).max(axis=0)

def calc(d,f):
 T,RH,P,R,U,B=f['X'].astype(float)
 assert T.size==8784 and np.isfinite([T,RH,P,R,U,B]).all()
 assert RH.min()>=0 and RH.max()<=100 and R.max()>100 and U.max()<150
 t=pd.date_range('2023-11-01',periods=len(T),freq='h')-pd.Timedelta(minutes=30)
 x=122+(d.j.iloc[0]+.5)/200;y=np.deg2rad(46-(d.i.iloc[0]+.5)/200)
 dec=.409*np.sin(2*np.pi*t.dayofyear.to_numpy()/365-1.39)
 ha=np.deg2rad(15*(t.hour.to_numpy()+.5-12)+x-135)
 up=np.sin(y)*np.sin(dec)+np.cos(y)*np.cos(dec)*np.cos(ha)
 east=-np.cos(dec)*np.sin(ha)
 north=np.cos(y)*np.sin(dec)-np.sin(y)*np.cos(dec)*np.cos(ha)
 H=d[['h'+str(i) for i in range(32)]].values
 sky=(np.cos(H)**2).mean(1)
 sector=np.rint(np.arctan2(east,north)*16/np.pi).astype(int)%32
 visible=(np.arcsin(np.clip(up,-1,1))[:,None]>H[:,sector].T)
 # Use the incident direct fraction removed by surrounding relief, keeping slope separate.
 diffuse=np.clip(1-R/(1361*np.maximum(.1,up)),.2,1)
 direct=np.maximum(0,R*(1-diffuse))*(up>0)
 norm=np.sqrt(1+d.gx.values**2+d.gy.values**2)
 tilt=np.clip((up[:,None]-east[:,None]*d.gx.values-north[:,None]*d.gy.values)/norm/np.maximum(.1,up[:,None]),0,4)
 rad=direct[:,None]*visible*tilt+(diffuse*R)[:,None]*sky
 # Wind-from sector. Two-sided and one-sided valley openings admit stronger flow.
 ws=np.rint(B*32/360).astype(int)%32
 opening=np.exp(-3*H)
 opening=(2*opening+np.roll(opening,1,axis=1)+np.roll(opening,-1,axis=1))/4
 wind=U[:,None]*opening[:,ws].T
 # Same meteorology for all sites in the parent. Annual retrieval has native grid elevation.
 z=float(f['z']);zbar=d.z.values.mean()
 dz=zbar-z if np.isfinite(z) else 0.
 tc=T-.0065*dz
 es=sat(tc);ea=sat(T)*RH/100*np.exp(-dz/8430)
 vpd=np.maximum(0,es-ea)
 gamma=.000665*101.3*np.exp(-zbar/8430)
 slope=4098*es/(tc+237.3)**2
 def demand(sw,u):
  return (slope[:,None]*.8*sw+1205*vpd[:,None]*(.003+.004*u))/(slope[:,None]+gamma)*3600/2.45e6
 # Pick a shared 30-day interval from above-canopy moisture deficit, independent of local habitat.
 ref=demand(R[:,None],U[:,None])[:,0]
 deficit=(ref-P).reshape(-1,24).sum(1)
 day=np.convolve(deficit,np.ones(30),'valid').argmax()
 peak=slice(day*24,(day+30)*24)
 E=demand(rad,wind)
 # Run a finite reservoir on the complete series. Reset at precipitation and very high humidity.
 def dry(cap):
  # Amount remaining is declining since last wetting event. A wet hour replenishes storage.
  recharge=((P>=.1)|(ea>=.95*es))&(tc>0)
  loss=E.cumsum(axis=0)
  since=loss-np.maximum.accumulate(np.where(recharge[:,None],loss,0),axis=0)
  return (since>=cap)&~recharge[:,None]
 drymask=dry(.2)
 d['peak']=longest(drymask[peak])
 d['annual']=longest(drymask)
 d['thin']=longest(dry(.1)[peak]);d['thick']=longest(dry(.4)[peak])
 d['peakday']=day+1
 for name,k in [('Y',slice(None)),('S',t.month.isin([5,6,7,8,9,10])),('W',~t.month.isin([5,6,7,8,9,10]))]:
  d['shade'+name]=1-(visible[k]*direct[k,None]).sum(0)/max(1,direct[k].sum())
  d['vent'+name]=wind[k].mean(0)
  dominant=np.bincount(ws[k],weights=U[k],minlength=32).argmax()
  d['prev'+name]=opening[:,dominant]
  d['dry'+name]=longest(drymask[k])
 return d

def attach(frame,out):
 r=pd.concat([pd.read_csv(p) for p in Path('relief').glob('terrain*.csv')])
 assert r.fine.is_unique
 d=frame.drop_duplicates('fine').reset_index(drop=True).join(r.set_index('fine'),on='fine')
 d=d.dropna(subset=['z30']).copy()
 for k in ['small','large']:d['log'+k]=np.log1p(d['dist'+k])
 rows=[]
 for _,h in d.groupby('parent'):
  i,j=round((46-(h.i.iloc[0]+.5)/200)*4),round((122+(h.j.iloc[0]+.5)/200)*4)
  with np.load(f'year/{i}_{j}.npz') as f:rows.append(calc(h.copy(),f))
 d=pd.concat(rows)
 cols=['distsmall','relsmall','distlarge','rellarge','steep','shadeY','ventY','peak','annual','peakday']
 d[cols].describe().T.to_csv(out/'features.csv')
 print(d[cols].describe().T)
 return frame.join(d.set_index('fine')[d.columns.difference(frame.columns)],on='fine')
