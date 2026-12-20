from pathlib import Path
import numpy as np,pandas as pd,sys,time,xarray as xr
from concurrent.futures import ThreadPoolExecutor
out=Path('out');out.mkdir(exist_ok=True)
part=int(sys.argv[1])
times=np.concatenate([pd.date_range(f"{yr}-01-01",f"{yr+1}-01-01",inclusive="left",freq="6h").to_numpy("datetime64[h]").reshape(-1,4)[:,:2].ravel() for yr in [2008,2013]])[part::20]
def open_ds(key):
    return xr.open_zarr("gs://gcp-public-data-arco-era5/ar/"+key,chunks=None,storage_options={"token":"anon"})
ml=open_ds("model-level-1h-0p25deg.zarr-v1")
sf=open_ds("full_37-1h-0p25deg-chunk-1.zarr-v3")
stations=pd.read_csv("obs/locations.csv")
stations=stations[~stations.station.isin([47624,47641,47651,47759,47761,47772,47780,47639])]
pts=sorted({(int(y*4)+i,int(x*4)+j) for y,x in stations[["LATITUDE","LONGITUDE"]].values for i in range(int(y*4-.41)-int(y*4),int(y*4+.41)-int(y*4)+2) for j in range(int(x*4-.55)-int(x*4),int(x*4+.55)-int(x*4)+2)})
def indices(ds):
    ys={float(v):i for i,v in enumerate(ds.latitude.values)}
    xs={float(v):i for i,v in enumerate(ds.longitude.values)}
    return np.array([ys[y/4] for y,x in pts]),np.array([xs[x/4] for y,x in pts])
iy,ix=indices(ml)
sy,sx=indices(sf)
fields=["geopotential","fraction_of_cloud_cover","specific_cloud_liquid_water_content","temperature","specific_humidity","u_component_of_wind","v_component_of_wind"]
def get(t):
    def load(ds,k):
        for i in range(6):
            try:
                if ds is sf:return ds[k].sel(time=t).transpose("latitude","longitude").values[sy,sx].copy()
                return ds[k].sel(time=t,hybrid=np.arange(100,138)).transpose("hybrid","latitude","longitude").values[:,iy,ix].T.copy()
            except Exception as e:
                print(t,k,str(e)[:150],flush=True)
                if i==5:raise
                time.sleep(4*(1+i))
    a=np.stack([load(ml,k) for k in fields]).astype("f4")
    a[0]/=9.80665
    b=np.stack([load(sf,k) for k in ["2m_temperature","2m_dewpoint_temperature","total_precipitation"]]).astype("f4")
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return a,b
print(len(times),len(pts),flush=True)
with ThreadPoolExecutor(3) as pool:
    values=[]
    for v in pool.map(get,times):
        values.append(v)
        if len(values)%10==0:print(len(values),flush=True)
np.savez_compressed(out/f"met{part}.npz",times=times,pts=pts,air=np.stack([a for a,b in values]),surface=np.stack([b for a,b in values]))
