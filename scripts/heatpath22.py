"""Topographic shade on a five-minute grid plus hourly shortwave screening."""
import numpy as np,pandas as pd
from pathlib import Path
from pyproj import Transformer

dates=pd.date_range('2023-11-01',periods=366)
summer=dates.month.isin([6,7,8])
warm=dates.month.isin(range(5,11))
# 04:00 to 20:00 JST plus margins. Require the entire path to start and end below horizon.
minutes=np.arange(180,1260,5)+2.5
g=2*np.pi/365*(dates.dayofyear.to_numpy()[:,None]-1+(minutes/60-12)/24)
eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
def runs(mask):
 t=np.arange(1,mask.shape[1]+1,dtype='i2')[None,:,None]
 return (t-np.maximum.accumulate(np.where(mask,np.int16(0),t),axis=1)).max(1)/12

def solar(d,f,cloud):
 R=f['X'][3].astype(float)
 assert R.size==8784 and np.isfinite(R).all()
 t=pd.date_range('2023-11-01',periods=len(R),freq='h')-pd.Timedelta(minutes=30)
 x=122+(d.j.iloc[0]+.5)/200;y=np.deg2rad(46-(d.i.iloc[0]+.5)/200)
 # Reproduce prior annual blocking exactly.
 dh=.409*np.sin(2*np.pi*t.dayofyear.to_numpy()/365-1.39)
 ah=np.deg2rad(15*(t.hour.to_numpy()+.5-12)+x-135)
 up=np.sin(y)*np.sin(dh)+np.cos(y)*np.cos(dh)*np.cos(ah)
 east=-np.cos(dh)*np.sin(ah)
 north=np.cos(y)*np.sin(dh)-np.sin(y)*np.cos(dh)*np.cos(ah)
 H=d[['h'+str(i) for i in range(32)]].values
 sector=np.rint(np.arctan2(east,north)*16/np.pi).astype(int)%32
 visible=np.arcsin(np.clip(up,-1,1))[:,None]>H[:,sector].T
 direct=np.maximum(0,R*np.clip(R/(1361*np.maximum(.1,up)),0,.8))*(up>0)
 d['shadeY']=1-(visible*direct[:,None]).sum(0)/max(1,direct.sum())
 ha=np.deg2rad((minutes+eq-720)/4+x-135)
 up=np.sin(y)*np.sin(dec)+np.cos(y)*np.cos(dec)*np.cos(ha)
 assert (up[:,[0,-1]]<0).all()
 east=-np.cos(dec)*np.sin(ha)
 north=np.cos(y)*np.sin(dec)-np.sin(y)*np.cos(dec)*np.cos(ha)
 az=np.arctan2(east,north)*16/np.pi%32
 k=np.floor(az).astype(int)
 w=(az-k)[:,:,None]
 horizon=(1-w)*H.T[k%32]+w*H.T[(k+1)%32]
 seen=np.arcsin(np.clip(up,-1,1))[:,:,None]>horizon
 # Correct slope orientation for meridian convergence of the local UTM grid.
 tr=Transformer.from_crs(4326,32600+int((x+180)//6)+1,always_xy=True)
 xx,yy=tr.transform(x,np.rad2deg(y));xn,yn=tr.transform(x,np.rad2deg(y)+.001)
 a=np.arctan2(xn-xx,yn-yy)
 ex=east*np.cos(a)+north*np.sin(a);ny=north*np.cos(a)-east*np.sin(a)
 light=seen&(up[:,:,None]>ex[:,:,None]*d.gx.values+ny[:,:,None]*d.gy.values)
 dark=~light.any(1)
 d['allshade']=dark.mean(0)
 d['summerShade']=dark[summer].mean(0)
 d['horizonShade']=(~seen.any(1)).mean(0)
 d['winterShade']=dark[~warm].mean(0)
 d['potential']=runs(light[summer]).mean(0)
 d['horizonRun']=runs(seen[summer]).mean(0)
 d['shortDay']=(light.sum(1)<=12).mean(0)
 # Hourly accumulated energy at timestamp h covers h-1 to h.
 beam=direct.reshape(366,24)[:,(minutes//60).astype(int)+1,None]
 sun=light&(beam>=50)
 lengths=runs(sun[warm])
 d['sunrun']=lengths[summer[warm]].mean(0)
 d['mayOct']=lengths.mean(0)
 d['p90']=np.quantile(lengths[summer[warm]],.9,axis=0)
 d['maxrun']=lengths[summer[warm]].max(0)
 d['strong']=runs(light[summer]&(beam[summer]>=120)).mean(0)
 # Shared meteorology at a common parent height. End-stamped hourly energy,
 # mean of bracketing temperature, humidity and cloud observations.
 from wetphysics import sat
 z=float(f['z']);dz=d.z.mean()-z if np.isfinite(z) else 0.
 temp,rh=f['X'][:2].astype(float)
 def midpoint(v):
  q=v.reshape(-1,24)
  idx=(minutes//60).astype(int)
  return (q[:,idx]+q[:,idx+1])/2
 temp=midpoint(temp)[summer];rh=midpoint(rh)[summer]
 tc=temp-.0065*dz
 deficit=np.maximum(0,sat(tc)-sat(temp)*rh/100*np.exp(-dz/8430))
 lc,dr,mid,high=cloud.astype(float)
 lc=midpoint(lc)/100
 clear_upper=(midpoint(mid)<=10)&(midpoint(high)<=10)
 dr=dr.reshape(92,24)[:,(minutes//60).astype(int)+1]
 height=np.maximum(up[summer],0)
 terrain=~light[summer]
 d['topo']=(height[:,:,None]*terrain).sum((0,1))/height.sum()
 # Low cloud overlapping terrain shadow, excluding appreciable higher cloud.
 weight=height*clear_upper
 assert weight.sum()>0
 d['overlap']=((weight*lc)[:,:,None]*terrain).sum((0,1))/weight.sum()
 d['lowshare']=(weight*lc).sum()/weight.sum()
 assert (d.overlap<=d.topo*height.sum()/weight.sum()+1e-8).all()
 daytime=height>.1
 for key,tlim,vlim in [('hot',25,1.5),('mild',23,1),('severe',30,2),
    ('relative',np.quantile(tc[daytime],.8),np.quantile(deficit[daytime],.8))]:
  hit=(tc>=tlim)&(deficit>=vlim)
  run=runs(sun[summer]&hit[:,:,None])
  d[key]=run.mean(0)
  if key=='hot':
   d['days']=(run>0).sum(0)
   d['extreme']=run.max(0)
   d['hourlyHot']=runs(light[summer]&((dr>=50)&hit)[:,:,None]).mean(0)
   d['hourlySun']=runs(light[summer]&(dr>=50)[:,:,None]).mean(0)
 assert (d.hot<=d.sunrun+1e-8).all() and (d.hot<=d.mild+1e-8).all() and (d.severe<=d.hot+1e-8).all()
 assert (d.hourlyHot<=d.hourlySun+1e-8).all()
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
  with np.load(f'year/{i}_{j}.npz') as f:rows.append(solar(h.copy(),f,np.load(f'jja/{i}_{j}.npz')['X']))
 d=pd.concat(rows)
 cols=['topo','sunrun','hot','mild','severe','relative','days','extreme','hourlyHot','hourlySun','overlap','lowshare']
 d[cols].describe().T.assign(nonzero=(d[cols]>0).sum()).to_csv(out/'features.csv')
 print(d[cols].describe().T)
 return frame.join(d.set_index('fine')[d.columns.difference(frame.columns)],on='fine')
