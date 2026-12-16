"""Extract one UTC day of the out-of-year comparison. Never substitute another date."""
from pathlib import Path
import argparse,csv,time
import numpy as np
import xarray as xr
from scripts.era5_model_levels import URI

SURF='gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'
def run(year,day):
    with open('docs/vertical_shape/native_columns.csv') as f:
        ids=np.array(sorted({int(row['native_id'])+1440*dy+dx for row in csv.DictReader(f)
                            for dy in [-1,0,1] for dx in [-1,0,1]}))
    assert len(ids)==36 and 1<=day<=7
    ds=xr.open_zarr(URI,chunks=None,storage_options={'token':'anon'})
    grid=xr.open_zarr(SURF,chunks=None,storage_options={'token':'anon'})
    lat=ids//1440/4-90;lon=ids%1440/4
    iy=np.array([np.where(ds.latitude.values==v)[0].item() for v in lat])
    ix=np.array([np.where(ds.longitude.values==v)[0].item() for v in lon])
    sp=grid['surface_pressure']
    assert sp.attrs['units'].lower()=='pa'
    names=dict(T='temperature',q='specific_humidity',cf='fraction_of_cloud_cover',z='geopotential',
               u='u_component_of_wind',v='v_component_of_wind')
    assert all(ds[names[k]].attrs['units'] in ('m s**-1','m s-1','m/s') for k in 'uv')
    levels=np.arange(109,138)
    pv=np.array(ds.fraction_of_cloud_cover.attrs['GRIB_pv']).reshape(2,138)[:,108:]
    utc=np.datetime64(f'{year}-07-{day:02d}T00','h')+np.arange(24)
    save={k:np.full((24,len(ids),len(levels)),np.nan,dtype='f4') for k in names}
    save['sp']=np.full((24,len(ids)),np.nan)
    for j,t in enumerate(utc):
        for k in [*names,'sp']:
            for trial in range(4):
                try:
                    if k=='sp':
                        a=sp.sel(time=t,latitude=xr.DataArray(lat,dims='site'),longitude=xr.DataArray(lon,dims='site')).values
                    else:
                        block=ds[names[k]].sel(time=t,hybrid=levels).transpose('hybrid','latitude','longitude').values
                        a=block[:,iy,ix].T.copy()
                        del block
                    if not np.isfinite(a).all():raise ValueError('non-finite values')
                    save[k][j]=a
                    break
                except Exception as exc:
                    print(t,k,trial,str(exc)[:160],flush=True)
                    if trial==3:raise
                    time.sleep(2**(trial+1))
        print(t,flush=True)
    save['z']=save['z']/9.80665
    assert (np.diff(save['z'],axis=2)<0).all() and (save['sp']>0).all()
    dest=Path('lee_cross/air');dest.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(dest/f'{year}070{day}.npz',ids=ids,utc=utc,level=levels,pv=pv,**save)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('year',type=int)
    parser.add_argument('day',type=int,choices=range(1,8))
    opts=parser.parse_args();run(opts.year,opts.day)
