"""Screening proxies. No observed fog, leaf water or under-canopy radiation."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio as rio

def terrain(d):
 # Nearest edge extension for adjacent DEM cells at tile seams.
 gx=np.zeros(len(d));gy=gx.copy()
 for (la,lo),h in d.groupby([d.lat.astype(int),d.lon.astype(int)]):
  with rio.open(f'dem/{la}_{lo}.tif') as src:
   a=src.read(1).astype(float)
   i,j=rio.transform.rowcol(src.transform,h.lon.values,h.lat.values)
   def get(di,dj):
    return a[(i+di).clip(0,a.shape[0]-1),(j+dj).clip(0,a.shape[1]-1)]
   gx[h.index]=(get(0,1)-get(0,-1))/(2*src.transform.a*111320*np.cos(np.deg2rad(h.lat.values)))
   gy[h.index]=(get(-1,0)-get(1,0))/(-2*src.transform.e*111320)
 return gx.clip(-2,2),gy.clip(-2,2)

def sat(t):return .6108*np.exp(17.27*t/(t+237.3))
def spells(mask):
 # Sum of run lengths divided by number of runs, resetting at sample boundaries.
 a=mask.reshape(-1,72,mask.shape[1])
 return np.stack([a.sum((0,1)),a[:,0].sum(0)+(a[:,1:]&~a[:,:-1]).sum((0,1))])

def attach(frame,out):
 d=frame.drop_duplicates('fine').reset_index(drop=True)
 gx,gy=terrain(d)
 norm=np.sqrt(1+gx**2+gy**2)
 lat=np.deg2rad(46-(d.i.values+.5)/200)
 lon=122+(d.j.values+.5)/200
 checks=[]
 zmean=d.groupby('parent').z.transform('mean').values
 for season,months in [('S',range(5,11)),('W',[11,12,1,2,3,4])]:
  store=[]
  for m in months:
   f=np.load(f'met/m{m}.npz')
   I=np.abs(f['lat'][:,None]-np.rad2deg(lat)).argmin(0)
   J=np.abs(f['lon'][:,None]-lon).argmin(0)
   X=f['X'][:,:,I,J].astype(float)
   temp,dew,base,cloud,sun=X.transpose(1,0,2)
   z=f['z'][I,J]
   dz=d.z.values-z
   tc=temp-273.15-.0065*dz
   ea=sat(dew-273.15)*np.exp(-dz/8430)
   es=sat(tc);vpd=np.maximum(es-ea,0)
   rh=np.minimum(1,ea/es)
   valid=np.isfinite(base)&(base>=0)&(base<20000)
   gap=base-dz
   low=np.clip(cloud,0,1)
   weight=np.where(valid,low,0)
   # Shortwave accumulated for preceding hour. Approximate mid-hour local solar direction.
   t=pd.DatetimeIndex(f['t'])-pd.Timedelta(minutes=30)
   dec=.409*np.sin(2*np.pi*t.dayofyear.to_numpy()[:,None]/365-1.39)
   ha=np.deg2rad(15*(t.hour.to_numpy()[:,None]+.5-12)+lon)
   up=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ha)
   east=-np.cos(dec)*np.sin(ha)
   north=np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(ha)
   beam=np.clip((up-east*gx-north*gy)/norm/np.maximum(.1,up),0,4)
   sw=np.maximum(sun,0)/3600
   frac=np.clip(1-sw/(1361*np.maximum(up,.1)),.2,1)
   rad=sw*((1-frac)*beam+frac*(1+1/norm)/2)
   # Potential daytime evaporation of a wet exposed surface. Fixed resistance, no longwave/storage.
   slope=4098*es/(tc+237.3)**2
   gamma=.000665*101.3*np.exp(-d.z.values/8430)
   def dry(r):
    return np.where(up>0,(slope*.8*r+1.2*1005*vpd/100)/(slope+gamma)*3600/2.45e6,0)
   iso_dz=zmean-z
   iso_tc=temp-273.15-.0065*iso_dz
   iso_es=sat(iso_tc)
   iso_slope=4098*iso_es/(iso_tc+237.3)**2
   iso_vpd=np.maximum(0,iso_es-sat(dew-273.15)*np.exp(-iso_dz/8430))
   iso_gamma=.000665*101.3*np.exp(-zmean/8430)
   iso=np.where(up>0,(iso_slope*.8*rad+1.2*1005*iso_vpd/100)/(iso_slope+iso_gamma)*3600/2.45e6,0)
   A=np.stack([weight*np.where(valid,gap,0),weight,weight*(gap<=0),dry(rad),dry(sw),np.ones_like(rad),iso])
   assert np.isfinite(A).all() and np.isfinite(rh).all()
   store.append(np.concatenate([A.reshape(7,2,72,-1).sum(2),np.stack([spells(rr>=.90) for rr in np.split(rh,2)],1)]))
   checks.append(dict(month=m,hours=len(t),valid_base=valid.mean(),p99_sw=np.percentile(sw,99),night_ratio=sw[up<-.1].mean()/max(1,sw.mean()),mean_rh=rh.mean(),mean_contact=A[2].mean()))
  total=np.sum(store,axis=0)
  for suf,a in [('',total.sum(1)),('23',total[:,0]),('24',total[:,1])]:
   h,n,c,e,flat,hrs,iso,wet,runs=a
   assert np.all(n>0)
   for k,v in dict(gap=h/n,contact=c/hrs,spell=wet/np.maximum(1,runs),dry=e/hrs,flat=flat/hrs,iso=iso/hrs).items():
    d[k+season+suf]=v
 pd.DataFrame(checks).to_csv(out/'weather.csv',index=False)
 print(pd.DataFrame(checks).round(4))
 return frame.join(d.set_index('fine')[d.columns.difference(frame.columns)],on='fine')
