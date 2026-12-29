"""Exploratory water storage model. All environmental parameters fixed without occurrence labels."""
from wetphysics import terrain,sat
import numpy as np,pandas as pd,rasterio as rio
from pathlib import Path
def horizons(d):
 angles=np.arange(16)*np.pi/8
 radius=np.array([100,200,300,450,600,800,1000,1250,1500])
 lat=d.lat.values[:,None,None];lon=d.lon.values[:,None,None]
 y=lat+np.cos(angles)[None,:,None]*radius/111320
 x=lon+np.sin(angles)[None,:,None]*radius/(111320*np.cos(np.deg2rad(lat)))
 tile=y.astype(int)*1000+x.astype(int)
 z=np.full(tile.shape,np.nan)
 for code in np.unique(tile):
  p=Path(f'dem/{code//1000}_{code%1000}.tif')
  if not p.exists():continue
  k=tile==code
  with rio.open(p) as src:
   i,j=rio.transform.rowcol(src.transform,x[k],y[k])
   z[k]=src.read(1)[i.clip(0,src.height-1),j.clip(0,src.width-1)]
 z[(z< -100)|(z>4500)]=np.nan
 dz=z-d.z.values[:,None,None]
 h=np.arctan(np.maximum(0,np.nan_to_num(np.nanmax(dz/radius,axis=2))))
 # Opposite enclosing walls, distinct from sky occlusion by a single ridge.
 d['valley']=np.sin(np.minimum(h[:,:8],h[:,8:])).mean(1)
 d['sky']=(np.cos(h)**2).mean(1)
 d['support']=np.isfinite(z).mean((1,2))
 return h
def attach(frame,out):
 d=frame.drop_duplicates('fine').reset_index(drop=True)
 h=horizons(d)
 r=pd.concat([pd.read_csv(p) for p in Path('sat').glob('part*.csv')])
 assert r.fine.is_unique
 print('satellite counts',r.count().to_dict())
 d=d.join(r.set_index('fine'),on='fine')
 d['ix']=np.arange(len(d))
 d['canopy']=(d.crown/100*(1-d.loss)).clip(0,1)
 print('canopy',d.canopy.describe(),'tree',d.trees.describe())
 d['canopy']=d.canopy.fillna(d.trees)
 d.loc[d.support<.9,'canopy']=np.nan
 canopy=d.canopy.fillna(0).values
 valley=d.valley.values
 sky=d.sky.values
 WX={}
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
   dz=zmean-z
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

   hour_sector=np.rint(np.arctan2(east,north)*8/np.pi).astype(int)%16
   direct=np.arcsin(np.clip(up,-1,1))>h[np.arange(len(d)),hour_sector]
   rad=sw*((1-frac)*beam*direct+frac*sky*(1+1/norm)/2)
   rain=np.load(f'met/rain{m}.npz')
   assert np.array_equal(rain['t'],f['t']) and np.array_equal(rain['lat'],f['lat']) and np.array_equal(rain['lon'],f['lon'])
   precip=1000*np.maximum(0,rain['X'][:,0,I,J])
   # Only liquid inputs. Ignore snowmelt. Common atmospheric forcing for all cells in parent.
   supply=np.where(tc>0,precip+.03*weight*(gap<=0),0)
   slope=4098*es/(tc+237.3)**2
   gamma=.000665*101.3*np.exp(-zmean/8430)
   trans=1-.85*canopy
   ra=100*(1+2*canopy+2*valley)
   loss=(slope*.8*rad*trans+1.2*1005*vpd/ra)/(slope+gamma)*3600/2.45e6
   assert np.isfinite(loss+supply).all()
   store.append(np.stack([supply,loss]).astype('f4'))
   checks.append(dict(month=m,hours=len(t),rain_mm=precip.sum(0).mean(),demand_mm=loss.sum(0).mean()))
  WX[season]=np.concatenate(store,axis=1).reshape(2,12,72,len(d))
 pd.DataFrame(checks).to_csv(out/'weather.csv',index=False)
 return frame.join(d.set_index('fine')[d.columns.difference(frame.columns)],on='fine'),WX

def simulate(w,ix,nd,cap):
 # Capacity and atmospheric retention are hypotheses. Stress counts unmet demand.
 supply,loss=np.take(w,ix,axis=3)
 limit=cap*np.clip(1+nd,.5,1.8)
 water=np.zeros((12,len(ix)))
 wet=[];stress=0.
 for t in range(72):
  available=np.minimum(limit,water+supply[:,t])
  water=np.maximum(0,available-loss[:,t])
  if t>=12:
   wet.append(water>.01)
   stress+=np.maximum(0,loss[:,t]-available).sum(0)
 mask=np.array(wet)
 n=mask[0].sum(0)+(mask[1:]&~mask[:-1]).sum((0,1))
 return mask.sum((0,1))/np.maximum(1,n),stress/30
def paired(a,b,cols,WX):
 a=a.copy();b=b.copy()
 for c in cols:
  keys=[c+str(i) for i in range(16)]
  ok=np.isfinite(a[keys].values)&np.isfinite(b[keys].values)
  for x in (a,b):
   x['n'+c]=ok.sum(1)
   x['nd'+c]=pd.DataFrame(np.where(ok,x[keys].values,np.nan)).median(1).values
   for suf,cap in [('',.2),('thin',.1),('thick',.4),('noND',.2)]:
    nd=np.zeros(len(x)) if suf=='noND' else x['nd'+c].values
    x['wet'+c+suf],x['stress'+c+suf]=simulate(WX[c],x.ix.values,nd,cap)
 return a,b
