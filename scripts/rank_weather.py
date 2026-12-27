from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.spatial import cKDTree
def sites():
    q=np.load("p/px.npz")
    i,j,z=q["i"].astype(int),q["j"].astype(int),q["z"]
    lat,lon=46-(i+.5)*.005,122+(j+.5)*.005
    dem=np.zeros((4400,5000),np.float32);dem[i,j]=z
    loc=pd.read_csv("obs/sites.csv")
    dist,idx=cKDTree(np.c_[lat,lon*.82]).query(np.c_[loc.lat,loc.lon*.82])
    loc["px"]=idx;loc["km"]=dist*111
    loc=loc[loc.km<=2].copy()
    loc["panel"]="airport"
    loc["area"]=loc.lat.floordiv(2).astype(int).astype(str)+"_"+loc.lon.floordiv(2).astype(int).astype(str)
    import ast,rasterio
    regions=ast.literal_eval(next(t.value for t in ast.parse(Path('scripts/rank_forests.py').read_text()).body if isinstance(t,ast.Assign)))
    rows=[]
    for area,(_,w,s,e,n) in regions.items():
        for a in np.flatnonzero((lat>s)&(lat<n)&(lon>w)&(lon<e)&(z>=200)):
            rows.append(dict(station=f'p{a}',area=area,lat=lat[a],lon=lon[a],elev=z[a],px=a,panel='forest'))
    d=pd.concat([loc,pd.DataFrame(rows)],ignore_index=True)
    with rasterio.open(next(Path('release').rglob('kiri_slope_cloud_500m.tif'))) as r:
        print(r.descriptions)
        assert r.shape==(4400,5000) and np.allclose(r.transform[:6],[.005,0,122,0,-.005,46])
        for k in ('warm','warm_high','warm_corrected','warm_1030'):
            v=r.read(r.descriptions.index(k)+1)[i[d.px],j[d.px]]
            d[k]=np.where(v==65535,np.nan,v*.0001)
    d=d.dropna(subset=['warm','warm_high','warm_1030','warm_corrected'])
    print(d.groupby('area').warm.agg(['size','mean']))
    d['cell']=d.groupby([(d.lat*4).round(),(d.lon*4).round(),(d.elev/50).round()]).ngroup()
    d.to_csv('grid.csv',index=False)
if sys.argv[1]=='grid':
    sites()
    sys.exit()
def era(month,part):
    import xarray as xr,time
    from concurrent.futures import ThreadPoolExecutor
    s=pd.read_csv("grid.csv").groupby("cell",as_index=False).agg(dict(lat="mean",lon="mean",elev="mean"))
    ds=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1",chunks=None,storage_options={"token":"anon"})
    ii=np.abs(ds.latitude.values[:,None]-s.lat.to_numpy()).argmin(0)
    jj=np.abs(ds.longitude.values[:,None]-s.lon.to_numpy()).argmin(0)
    k=np.arange(len(s));e=s.elev.to_numpy()
    def one(t):
        def get(v):
            for a in range(5):
                try:return ds[v].sel(time=t.floor("h").to_datetime64(),hybrid=np.arange(88,138)).transpose("hybrid","latitude","longitude").values[:,ii,jj].astype(float)[::-1]
                except Exception:
                    if a==4:raise
                    time.sleep(2+a)
        z=get("geopotential")/9.80665
        temp=get("temperature")-273.15
        q=get("specific_humidity")
        liquid=get("specific_cloud_liquid_water_content")*1e3
        omega=get("vertical_velocity")
        pressure=1013.25*(1-z/44330)**5.255
        rh=np.clip(q*pressure/(.622+.378*q)/(6.112*np.exp(17.67*temp/(temp+243.5))),0,1.1)
        cc=get("fraction_of_cloud_cover")
        data=dict(utc=t,cell=s.cell,upper=np.nanmax(np.where((z>=4000)&(z>=e+3000),cc,np.nan),axis=0))
        for name,mask in [("low",(z>=e)&(z<e+2000))]:
            masked=lambda x:np.where(mask,x,np.nan)
            data[name+"_lwc"]=np.nanmax(masked(liquid),axis=0)
            data[name+"_rh"]=np.nanmax(masked(rh),axis=0)
            data[name+"_omega"]=np.nanmean(masked(omega),axis=0)
        return pd.DataFrame(data)
    times=[pd.Timestamp(y,m,day)+pd.Timedelta(hours=[-1,1,3,6][(u+m+y)%4]) for y in (2024,2025) for m in range(5,11) for u,day in enumerate([3,7,11,15,19,23,26,28])][part::12]
    with ThreadPoolExecutor(2) as ex:
        d=pd.concat(ex.map(one,times),ignore_index=True)
    print(d.describe())
    d.to_csv(f"part_{part}.csv.gz",index=False)
era(None,int(sys.argv[1]))
