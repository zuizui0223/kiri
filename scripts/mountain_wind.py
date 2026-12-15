"""Read 2020 ERA5 ARCO hourly columns, using only original model levels."""
import csv,sys,time
from pathlib import Path
import numpy as np
import xarray as xr
from scripts.era5_model_levels import URI

def run(month,part):
    with open('docs/vertical_shape/native_columns.csv') as f: rows=list(csv.DictReader(f))
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    def index(k):
        return np.array([np.where(ds[k].values==float(r[k]))[0].item() for r in rows])
    iy,ix=index('latitude'),index('longitude')
    levels=np.arange(91,138)
    times=np.datetime64(f'2020-{month:02d}-01T00','h')+np.arange(part*42,(part+1)*42)
    names=['u_component_of_wind','v_component_of_wind']
    assert all(ds[n].attrs['units'] in ('m s**-1','m s-1','m/s') for n in names)
    data=np.full((len(times),len(rows),2,len(levels)),np.nan,dtype='f4')
    for j,t in enumerate(times):
        for retry in range(3):
            try:
                for k,name in enumerate(names):
                    a=ds[name].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
                    data[j,:,k]=a[:,iy,ix].T
                    del a
                if not np.isfinite(data[j]).all():raise ValueError('nonfinite data')
                break
            except Exception as e:
                print(t,str(e)[:200],flush=True);data[j]=np.nan
                if j==0 and retry==2:raise
                time.sleep(2)
        if j%6==0:print(t,flush=True)
    Path('wind').mkdir(exist_ok=True)
    np.savez_compressed(f'wind/{month:02d}_{part}.npz',utc=times,ids=[int(r['native_id']) for r in rows],
                        level=levels,u=data[:,:,0],v=data[:,:,1])
    assert np.isfinite(data).all()
    print('valid hours',np.isfinite(data).all(axis=(1,2,3)).sum(),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))

