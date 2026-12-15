"""Read 2020 ERA5 ARCO hourly columns, using only original model levels."""
import csv,sys,time
from pathlib import Path
import numpy as np
import xarray as xr
from scripts.era5_model_levels import URI

def run(month,part):
    with open('docs/vertical_shape/native_columns.csv') as f: rows=list(csv.DictReader(f))
    ids=sorted({int(r['native_id'])+1440*dy+dx for r in rows for dy in (-1,0,1) for dx in (-1,0,1)})
    rows=[dict(native_id=i,latitude=i//1440/4-90,longitude=i%1440/4) for i in ids]
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    def index(k):
        return np.array([np.where(ds[k].values==float(r[k]))[0].item() for r in rows])
    iy,ix=index('latitude'),index('longitude')
    levels=np.arange(109,138)
    times=np.datetime64(f'2020-{month:02d}-01T00','h')+np.arange(part*42,(part+1)*42)
    names=['temperature','specific_humidity','fraction_of_cloud_cover','geopotential']
    surf=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
    sp=surf['surface_pressure']
    assert sp.attrs['units'].lower()=='pa'
    pv=np.asarray(ds.fraction_of_cloud_cover.attrs['GRIB_pv']).reshape(2,138)[:,108:]
    pressures=np.full((42,len(rows)),np.nan)
    lat=ds.latitude.values[iy];lon=ds.longitude.values[ix]
    data=np.full((len(times),len(rows),4,len(levels)),np.nan,dtype='f4')
    for j,t in enumerate(times):
        for retry in range(3):
            try:
                for k,name in enumerate(names):
                    a=ds[name].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
                    data[j,:,k]=a[:,iy,ix].T
                    del a
                pressures[j]=sp.sel(time=t,latitude=xr.DataArray(lat,dims='site'),longitude=xr.DataArray(lon,dims='site')).values
                if not np.isfinite(pressures[j]).all() or not np.isfinite(data[j]).all():raise ValueError('nonfinite data')
                break
            except Exception as e:
                print(t,str(e)[:200],flush=True);data[j]=np.nan
                if j==0 and retry==2:raise
                time.sleep(2)
        if j%6==0:print(t,flush=True)
    Path('sourceair').mkdir(exist_ok=True)
    np.savez_compressed(f'sourceair/{month:02d}_{part}.npz',utc=times,ids=[int(r['native_id']) for r in rows],
                        level=levels,T=data[:,:,0],q=data[:,:,1],cf=data[:,:,2],z=data[:,:,3]/9.80665,sp=pressures,pv=pv)
    assert np.isfinite(data).all() and np.isfinite(pressures).all()
    print('valid hours',np.isfinite(data).all(axis=(1,2,3)).sum(),flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:]))


