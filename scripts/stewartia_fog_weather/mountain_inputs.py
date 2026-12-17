from foreign_dem import coords,tiles
from annual_net import S,load,R,np,pickle
from pathlib import Path
import json,rasterio
from functools import lru_cache
@lru_cache(6)
def dem(i,j):
 name=f'N{j:02}_00_{"E" if i>=0 else "W"}{abs(i):03}'
 with rasterio.open('Copernicus_DSM_COG_30_'+name+'_00_DEM.tif') as ds:
    return ds.read(1).clip(0)
def terrain(x,y):
 az=np.deg2rad(np.arange(360))[:,None]
 r=np.arange(.1,6.01,.1)
 a=x+r*np.sin(az)/(111.32*np.cos(np.deg2rad(y)))
 b=y+r*np.cos(az)/111.32
 z=np.full(a.shape,np.nan)
 for i in np.unique(np.floor(a).astype(int)):
    for j in np.unique(np.floor(b).astype(int)):
        m=(np.floor(a)==i)&(np.floor(b)==j)
        if not m.any():continue
        h=dem(i,j)
        z[m]=h[np.clip(((j+1-b[m])*h.shape[0]).astype(int),0,h.shape[0]-1),np.clip(((a[m]-i)*h.shape[1]).astype(int),0,h.shape[1]-1)]
 assert np.isfinite(z).all()
 z=np.roll(z,5,axis=0).reshape(36,10,-1).mean(1)
 base=z[:,r<=.5].mean()
 far=z[:,r>=3].mean(1)
 sky=np.arctan((z[:,r>=.5]-base)/(r[r>=.5]*1000)).max(1).clip(0)
 return base,far,sky
def design(x,y,h,offset):
 z,far,sky=terrain(x,y)
 t,d,w,c,theta=[np.array(h[k],float) for k in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low','wind_direction_10m']]
 j=((theta+5)//10).astype(int)%36
 w/=3.6;c/=100
 dep=(t-d).clip(0)
 lcl=125*dep
 reach=c/(1+np.exp((lcl-(z-far[j]).clip(0))/80))
 m=np.array(h['time'],dtype='datetime64[h]')+np.timedelta64(offset,'h')
 b=m.astype('datetime64[M]').astype(int)%12+12*((m.astype(int)%24<6)|(m.astype(int)%24>=18))
 v=np.c_[t,dep,w,c,c*(lcl<125),reach,reach*w*np.exp(-sky[j]/.1),(lcl<125)*(w<2)]
 a=np.array([np.r_[z,np.sin(i*np.pi/6),np.cos(i*np.pi/6),i//12,z-far.mean(),far.std(),sky.mean(),(sky<.025).mean(),v[b==i].mean(0)] for i in range(24)])
 assert np.isfinite(a).all()
 return a
def build():
 data={}
 ext={}
 for p in Path('.').glob('ext_era_*.json'):ext.update(json.load(open(p)))
 for s,d in sorted(ext.items()):
    x,y=coords(s)
    try:data[s]=design(x,y,d['hourly'],round(x/15))
    except rasterio.errors.RasterioIOError as err:print(s,err)
 other=json.load(open('other_wind2016.json'));directions=json.load(open('direction2016.json'))
 for s in S:
    if s in other:h=other[s]['hourly']
    else:
        h=json.load(open('era_'+s+'_2016.json'))['hourly']
        h.update(directions[s]['hourly'])
    data[s]=design(*R[s][:2],h,9)
 print(len(data),len(ext),len(S))
 pickle.dump(data,open('mountain_inputs.pkl','wb'))
if __name__=='__main__':build()
