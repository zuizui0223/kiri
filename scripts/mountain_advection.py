import sys,time
import numpy as np,pandas as pd,xarray as xr
from concurrent.futures import ThreadPoolExecutor
from scripts.era5_model_levels import URI
ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
coords={'A':(174,55,2160,2515),'S':(157,63,820.6,1613),'P':(178,102,1093,2509),'C':(179,90,1450,2186)}
e=pd.read_csv('docs/within_column/humidity/hours.csv',dtype=str)
k=int(sys.argv[1])

e=pd.concat([e.assign(lag=h,valid=pd.to_datetime(e.slot,format='%Y%m%d%H')-pd.Timedelta(hours=h)) for h in (1,3)],ignore_index=True)
e=e[e.valid.isin(sorted(e.valid.unique())[k::20])]
def one(item):
    t,g=item
    for attempt in range(6):
        try:
            fields=[]
            for n in ['geopotential','fraction_of_cloud_cover']:
                arr=ds[n].sel(time=t,hybrid=np.arange(85,138)).transpose('hybrid','latitude','longitude').values
                fields.append(np.stack([arr[::-1,i-12:i+13,j-12:j+13] for i,j,_,_ in (coords[p] for p in g.p)]))
                del arr
            z,c=fields
            z=z/9.80665
            assert np.all(np.diff(z,axis=1)>0) and np.isfinite(c).all()
            result=[]
            for ix,p in enumerate(g.p):
                for height in coords[p][2:]:
                    h=height+2
                    a=z[ix];b=c[ix]
                    y,x=np.indices(a.shape[1:])
                    r=np.clip((a<h).sum(axis=0),1,len(a)-1)
                    f=(h-a[r-1,y,x])/(a[r,y,x]-a[r-1,y,x])
                    result.append(np.where((f>=0)&(f<=1),b[r-1,y,x]*(1-f)+b[r,y,x]*f,np.nan))
            return g.index.values,np.array(result,dtype='f4').reshape(len(g),2,25,25)
        except Exception as err:
            print(t,str(err)[:120],flush=True)
            if attempt==5:raise
            time.sleep(4)
with ThreadPoolExecutor(2) as pool:
    ids,values=zip(*pool.map(one,e.groupby('valid')))
np.savez_compressed(f'adv{k}.npz',ids=np.concatenate(ids),cf=np.concatenate(values))
