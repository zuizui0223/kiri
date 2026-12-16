"""Read 2020 ERA5 ARCO hourly columns, using only original model levels."""
import csv,sys,time
from pathlib import Path
import numpy as np
import xarray as xr
from scripts.era5_model_levels import URI

def run(month,part):
    rows=[dict(latitude=i/4-90,longitude=j/4,native_id=i*1440+j) for i in range(480,497) for j in range(516,529)]
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    def index(k):
        return np.array([np.where(ds[k].values==float(r[k]))[0].item() for r in rows])
    iy,ix=index('latitude'),index('longitude')
    levels=np.arange(91,138)
    times=np.datetime64(f'2020-{month:02d}-01T00','h')+np.arange(part*93,(part+1)*93)
    names=['temperature','specific_humidity','geopotential','fraction_of_cloud_cover','specific_cloud_liquid_water_content']
    surf=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
    sp=surf['surface_pressure']
    rad=surf['surface_solar_radiation_downwards']
    assert rad.attrs['units']=='J m**-2'
    solar=np.full((len(times),len(rows)),np.nan)
    assert sp.attrs['units'].lower()=='pa'
    pv=np.asarray(ds.fraction_of_cloud_cover.attrs['GRIB_pv']).reshape(2,138)[:,90:]
    pressures=np.full((len(times),len(rows)),np.nan)
    lat=ds.latitude.values[iy];lon=ds.longitude.values[ix]
    data=np.full((len(times),len(rows),5,len(levels)),np.nan,dtype='f4')
    def fetch(j,t):
        for retry in range(5):
            try:
                for k,name in enumerate(names):
                    a=ds[name].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
                    data[j,:,k]=a[:,iy,ix].T
                    del a
                solar[j]=rad.sel(time=t,latitude=xr.DataArray(lat,dims='site'),longitude=xr.DataArray(lon,dims='site')).values/3600
                assert np.isfinite(solar[j]).all()
                pressures[j]=sp.sel(time=t,latitude=xr.DataArray(lat,dims='site'),longitude=xr.DataArray(lon,dims='site')).values
                if not np.isfinite(pressures[j]).all() or not np.isfinite(data[j]).all():raise ValueError('nonfinite data')
                break
            except Exception as e:
                print(t,str(e)[:200],flush=True);data[j]=np.nan
                if retry==4:raise
                time.sleep(2)
        if j%6==0:print(t,flush=True)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch,range(len(times)),times))
    Path('thermo').mkdir(exist_ok=True)
    np.savez_compressed(f'thermo/{month:02d}_{part}.npz',solar=solar,utc=times,ids=[int(r['native_id']) for r in rows],
                        level=levels,T=data[:,:,0],q=data[:,:,1],sp=pressures,pv=pv,height_gpm=data[:,:,2]/9.80665,cf=data[:,:,3],clwc_kgkg=data[:,:,4])
    assert np.isfinite(data).all() and np.isfinite(pressures).all()
    print('valid hours',np.isfinite(data).all(axis=(1,2,3)).sum(),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))


