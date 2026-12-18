from pathlib import Path
import pandas as pd,numpy as np
from scripts.ground_core import profile_at,bilinear_corners
root=Path('inputs')
sites=pd.concat([pd.read_csv(f,dtype={'STATION':str,'times':str}) for f in sorted(root.glob('*.csv')) if f.stat().st_size>5],ignore_index=True)
sites=sites.sort_values(['known','STATION'],ascending=False).drop_duplicates(['lat','lon'])
assert sites.STATION.is_unique
sites['year']=2024
sites.to_csv('ext_out/screen.csv',index=False)
sites=sites[(sites.dem-sites.z).abs()<=100].copy()
lines=np.stack([np.load(root/(k+'.npy')) for k in sites.STATION])
ids,w=bilinear_corners(sites.lon,sites.lat)
rows=[]
for file in sorted(root.glob('p*.npz')):
 f=np.load(file)
 ix=np.searchsorted(f['ids'],ids)
 assert np.array_equal(f['ids'][ix],ids)
 h,c=f['h'][:,ix],f['c'][:,ix]
 p=sites.copy()
 p['slot']=pd.to_datetime(file.stem[1:],format='%Y%m%d%H',utc=True)
 z=p.dem.to_numpy()
 lo=np.floor(z/50)*50
 low,below,_=profile_at(h.reshape(50,-1),c.reshape(50,-1),np.tile(lo,4))
 high=profile_at(h.reshape(50,-1),c.reshape(50,-1),np.tile(lo+50,4))[0]
 v=low.reshape(w.shape)+(high-low).reshape(w.shape)*(z-lo)/50
 p['mci']=(v*w).sum(0)
 h=(h[-23:]*w).sum(1).T[:,::-1]
 T,q,u,v=(f['v'][:,:,ix]*w).sum(2).transpose(0,2,1)[:,:,::-1]
 def layer(x):
  return np.array([np.interp(np.arange(100,601,100),z-z[0]+10,y) for z,y in zip(h,x)])
 U,V=layer(u).mean(1),layer(v).mean(1)
 p['speed']=np.hypot(U,V)
 az=np.rint(np.degrees(np.arctan2(-V,-U))/5).astype(int)
 foot=lines[np.arange(len(p))[:,None],(az[:,None]+np.arange(-3,4))%72].mean(1)
 p['slope']=(p.dem-foot)/3000
 temp,hum=layer(T),layer(q)
 pres=101325*np.exp(-(h[:,0,None]-10+np.arange(100,601,100))/8300)
 e=hum*pres/(.622+.378*hum)
 loge=np.log(np.maximum(e[:,0],1)/611.2)
 td=273.15+243.5*loge/(17.67-loge)
 p['lcl']=125*np.maximum(temp[:,0]-td,0)
 p['rh']=e[:,0]/(611.2*np.exp(17.67*(temp[:,0]-273.15)/(temp[:,0]-29.65)))
 p['nd2']=9.80665/temp.mean(1)*(9.80665/1004-(temp[:,0]-temp[:,-1])/500)
 rows.append(p[p.times.str.split().apply(lambda a:isinstance(a,list) and file.stem[1:] in a)])
a=pd.concat(rows,ignore_index=True)
t=a.slot.dt
g=2*np.pi/365*(t.dayofyear-1+(t.hour-12)/24)
dec=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
h=np.radians(t.hour*15+a.lon+eq/4-180);l=np.radians(a.lat)
a['solar']=np.degrees(np.arcsin(np.sin(l)*np.sin(dec)+np.cos(l)*np.cos(dec)*np.cos(h)))
a['night']=(a.solar<=0).astype(int)
a['date']=t.date
a['sin']=np.sin(g);a['cos']=np.cos(g)
print(a.groupby('region').STATION.nunique(),a.slot.nunique())
a.drop(columns=['times','matched','known']).to_csv('ext_out/weather.csv.gz',index=False)
