import sys,time
import numpy as np,pandas as pd,xarray as xr
from concurrent.futures import ThreadPoolExecutor
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
qkey=next(k for k in ['specific_humidity','q'] if k in ds)
coords={'A':(174,55,2160,2515),'S':(157,63,820.6,1613),'P':(178,102,1093,2509),'C':(179,90,1450,2186)}
e=pd.read_csv('docs/within_column/humidity/hours.csv',dtype=str)
k=int(sys.argv[1])
e=e[e.slot.isin(e.slot.unique()[k::20])]
def one(item):
    t,g=item
    i,j,lo,hi=np.array([coords[p] for p in g.p]).T
    for attempt in range(5):
        try:
            z,q=[ds[n].sel(time=pd.to_datetime(t,format='%Y%m%d%H'),hybrid=np.arange(85,138)).transpose('hybrid','latitude','longitude').values[:,i.astype(int),j.astype(int)].T[:,::-1].copy() for n in ['geopotential',qkey]]
            z=z/9.80665
            assert np.all(np.diff(z)>0) and np.isfinite(q).all()
            out=g.copy()
            for label,h in [('ql',lo),('qh',hi)]:
                out[label]=[np.interp(a+2,b,c,left=np.nan,right=np.nan) for a,b,c in zip(h,z,q)]
            return out
        except Exception:
            if attempt==4:raise
            time.sleep(3)
with ThreadPoolExecutor(2) as pool:
    pd.concat(list(pool.map(one,e.groupby('slot')))).to_csv(f'humidity{k}.csv',index=False)
