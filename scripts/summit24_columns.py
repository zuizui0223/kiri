import sys,time
import numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scripts import global_visibility as gv
from kiri.satellite_metrics import solar_elevation
sites=pd.read_csv("scripts/summit_sites.csv",dtype={'sid':str})
slots=pd.date_range("2024-01-01","2025-01-01",freq="6h",inclusive="left")
slots=slots[slots.day.isin([1,5,9,13,17,21,25,28])]
assert len(slots)==384 and len(sites)==48
def labels():
    gv.YEAR=2024
    def one(r):
        try:
            d,_=gv.process((f"2024/{r.sid}.csv","summit"))
            ok=(d.STATION==r.sid)&(abs(d.ELEVATION-r.z)<=10)&(abs(d.LATITUDE-r.lat)<.01)&(abs(d.LONGITUDE-r.lon)<.01)
            d=d[ok].set_index("slot").reindex(slots.tz_localize('UTC'))
            return d.fog.to_numpy(float)
        except Exception as e:
            print(r.sid,str(e)[:160],flush=True)
            return np.full(len(slots),np.nan)
    with ThreadPoolExecutor(4) as pool:y=np.stack(list(pool.map(one,sites.itertuples())))
    sun=np.stack([solar_elevation(slots,r.lon,r.lat) for r in sites.itertuples()])
    np.savez_compressed("labels.npz",y=y,sun=sun,ids=sites.sid.to_numpy(str),slot=slots.to_numpy())
    print("reports",np.isfinite(y).sum(),"events",np.nansum(y))
def fetch(k):
    import xarray as xr
    from scripts.era5_model_levels import URI
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    levels=np.arange(85,138)
    times=slots.to_numpy()[k::12]
    iy=np.argmin(abs(ds.latitude.values[:,None]-sites.lat.values),axis=0)
    ix=np.argmin(abs(ds.longitude.values[:,None]-sites.lon.values%360),axis=0)
    dy,dx=np.array([(0,0)]+[(i,j) for i in [-1,0,1] for j in [-1,0,1] if i or j]).T
    yy=iy[:,None]+dy
    xx=(ix[:,None]+dx)%ds.sizes['longitude']
    lat,lon=ds.latitude.values[yy],ds.longitude.values[xx]
    def one(t):
        for attempt in range(5):
            try:
                a=[]
                for n in ['temperature','geopotential','fraction_of_cloud_cover']:
                    f=ds[n].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
                    a.append(f[:,yy,xx].transpose(1,2,0).copy())
                    del f
                x=np.stack(a)
                assert np.isfinite(x).all()
                return x
            except Exception as e:
                print(str(e)[:160],flush=True)
                if attempt==4:raise
                time.sleep(3)
    with ThreadPoolExecutor(2) as p:data=np.stack(list(p.map(one,times)))
    np.savez_compressed(f'summit{k}.npz',slot=times,ids=sites.sid.to_numpy(str),level=levels,T=data[:,0,:,0],z=data[:,1,:,0]/9.80665,cf=data[:,2,:,0],
        lat=lat,lon=lon,nz=data[:,1,:,1:]/9.80665,nc=data[:,2,:,1:])
if __name__=='__main__':
    if sys.argv[1]=='labels':labels()
    else:fetch(int(sys.argv[1]))
