from era_inputs import *
from learn import F
import rasterio
from functools import lru_cache
from inputs_weather import dem
@lru_cache(8)
def tile(x,y):
 n=f'N{y}_00_E{x}'
 if n not in dem:return None
 with rasterio.open(f'Copernicus_DSM_COG_30_{n}_00_DEM.tif') as f:
    return f.read(1).astype(float).clip(0)
def horizon(s):
 x,y=R[s][:2]
 # Mean terrain sampled at 3-6 km in 10 degree sectors.
 az=np.deg2rad(np.arange(360))[:,None]
 r=np.arange(3.,6.01,.1)
 a=x+r*np.sin(az)/(111.32*np.cos(np.deg2rad(y)))
 b=y+r*np.cos(az)/111.32
 z=np.full(a.shape,np.nan)
 for i in np.unique(a.astype(int)):
    for j in np.unique(b.astype(int)):
        h=tile(i,j)
        if h is None:continue
        mask=(a.astype(int)==i)&(b.astype(int)==j)
        z[mask]=h[np.clip(((j+1-b[mask])*1200).astype(int),0,1199),np.clip(((a[mask]-i)*1200).astype(int),0,1199)]
 if not np.isfinite(z).all():return
 return np.roll(z,5,axis=0).reshape(36,-1).mean(1)
def prepare(use_all=True):
 dest={}
 for y in [2012,2016]:
    dirs=json.load(open(f'direction{y}.json'))
    others=json.load(open(f'other_wind{y}.json')) if use_all else {}
    for s in sorted(list(dirs)+list(others)):
        topo=horizon(s)
        if topo is None:
            print('incomplete DEM',s)
            continue
        if s in dirs:
            a=json.load(open(f'era_{s}_{y}.json'))['hourly']
            a.update(dirs[s]['hourly'])
        else:a=others[s]['hourly']
        t,d,w,c,theta=[np.array(a[k],float) for k in ['temperature_2m','dew_point_2m','wind_speed_10m','cloud_cover_low','wind_direction_10m']]
        assert np.isfinite(np.c_[t,d,w,c,theta]).all()
        assert len(t)==8784
        w=w/3.6;c=c/100
        dep=(t-d).clip(0)
        # Continuous saturation proxy. No observed cloud-base height assumed.
        wet=np.exp(-dep/2)
        sector=((theta+5)//10).astype(int)%36
        z=F[s][0,0]
        angle=[]
        for rotate in [0,18]:
            u=topo[(sector+rotate)%36]
            lift=(z-u)/1000
            angle.extend([wet*c*w*lift.clip(0),wet*c*w*(-lift).clip(0),wet*c*(u<1)*(w>1)])
        v=np.column_stack([wet,wet*c,wet*(w<2),*angle])
        dt=np.array(a['time'],dtype='datetime64[h]')+np.timedelta64(9,'h')
        b=dt.astype('datetime64[M]').astype(int)%12+12*((dt.astype(int)%24<6)|(dt.astype(int)%24>=18))
        monthly=np.array([v[b==i].mean(0) for i in range(24)])
        dest.setdefault(s,[]).append(monthly)
 return {s:np.mean(v,axis=0) for s,v in dest.items() if len(v)==2}
if __name__=='__main__':
 a=prepare()
 print('n',len(a))
 pickle.dump(a,open('terrain_wind.pkl','wb'))
