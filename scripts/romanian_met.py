import sys,io,itertools,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np,xarray as xr
from scripts import global_visibility as gv
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})

def wind(axis):
    for key in [axis+'_component_of_wind',axis,'wind_'+axis,axis+'_component_of_wind_on_model_levels']:
        if key in ds:return key
    raise ValueError(list(ds.data_vars))
fields=['geopotential','temperature',wind('u'),wind('v')]
print(fields,flush=True)
k=int(sys.argv[1])
ev=pd.read_csv('docs/within_column/transfer/hours.csv',dtype=str)
ev['slot']=pd.to_datetime(ev.slot,format='%Y%m%d%H')
ev=ev[ev.slot.isin(ev.slot.unique()[k::20])]
def one(item):
    t,g=item
    ix=np.where(g.p=='C',90,102)
    iy=np.where(g.p=='C',179,178)
    for attempt in range(5):
        try:
            z,T,u,v=[ds[n].sel(time=t,hybrid=np.arange(85,138)).transpose('hybrid','latitude','longitude').values[:,iy,ix].T[:,::-1].copy() for n in fields]
            z=z/9.80665
            assert np.all(np.diff(z)>0) and np.isfinite(T+u+v).all()
            out=g.copy()
            for col,h in [('l',np.where(g.p=='C',1452,1095)),('h',np.where(g.p=='C',2188,2511))]:
                for name,f in [('t',T),('u',u),('v',v)]:
                    out[name+col]=[np.interp(a,b,c,left=np.nan,right=np.nan) for a,b,c in zip(h,z,f)]
            return out
        except Exception:
            if attempt==4:raise
            time.sleep(3)
with ThreadPoolExecutor(2) as pool:out=list(pool.map(one,ev.groupby('slot')))
pd.concat(out).to_csv(f'met{k}.csv',index=False)
