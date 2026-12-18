import pandas as pd,numpy as np,netCDF4 as nc,requests,sys,xml.etree.ElementTree as ET
from pyproj import Proj
from scripts.global_visibility import get,session
s=session()
base='https://noaa-goes16.s3.amazonaws.com/'
d=pd.read_csv('probabilities.csv.gz',dtype={'STATION':str},parse_dates=['slot'])
def scan(t,product,var,points,grid=None):
    prefix=t.strftime('ABI-L2-'+product+'/%Y/%j/%H/OR_ABI-L2-'+product+'-M6_G16_s%Y%j%H')
    xml=ET.fromstring(get(s,base,params={'list-type':'2','prefix':prefix}).content)
    keys=sorted(x.text for x in xml.findall('.//{*}Key'))
    key=next(k for k in keys if int(k.split('_s')[1][9:11])<=5)
    with nc.Dataset('g.nc',memory=get(s,base+key).content) as ds:
        a=ds['goes_imager_projection']
        h=a.perspective_point_height
        pr=Proj(proj='geos',h=h,lon_0=a.longitude_of_projection_origin,sweep=a.sweep_angle_axis,a=a.semi_major_axis,b=a.semi_minor_axis)
        x,y=pr(points.lon.values,points.lat.values)
        ix=np.argmin(abs(ds['x'][:].data[:,None]*h-x),axis=0)
        iy=np.argmin(abs(ds['y'][:].data[:,None]*h-y),axis=0)
        v=ds[var][:].astype(float).filled(np.nan)
        if not rows:print(key,ds[var],ds.time_coverage_start,flush=True)
        if grid is not None:
            X,Y=grid
            xx,yy=ds['x'][:].data*h,ds['y'][:].data*h
            i=np.argmin(abs(xx[:,None,None]-X[None,:,:]),axis=0)
            j=np.argmin(abs(yy[:,None,None]-Y[None,:,:]),axis=0)
            return v[j[:,:,None],i[:,None,:]],key
        grid=(ds['x'][:].data[ix[:,None]+np.arange(-5,6)]*h,ds['y'][:].data[iy[:,None]+np.arange(-5,6)]*h)
        assert np.all((ix>=5)&(iy>=5)&(ix<v.shape[1]-5)&(iy<v.shape[0]-5))
        X,Y=grid
        L,B=pr(*np.broadcast_arrays(X[:,None,:],Y[:,:,None]),inverse=True)
        dx=(L-points.lon.values[:,None,None])*111200*np.cos(np.radians(points.lat.values[:,None,None]))
        dy=(B-points.lat.values[:,None,None])*111200
        return np.stack([v[j-5:j+6,i-5:i+6] for i,j in zip(ix,iy)]),dx,dy,key
rows=[]
import numpy as np,pandas as pd,xarray as xr,sys,time
from pathlib import Path
from scripts import ground_core as mci
from scripts.era5_model_levels import URI
from scripts.era5_model_levels import ALIASES
def select_unique(ds,key):
    [name]=[k for k in ALIASES[key] if k in ds]
    return name
from concurrent.futures import ThreadPoolExecutor
ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
geo=select_unique(ds,"geopotential_m2_s2")

print(list(ds.data_vars),flush=True)
keys=[geo,select_unique(ds,'temperature_K'),select_unique(ds,'specific_humidity_kg_kg')]
for opts in [('u_component_of_wind','u'),('v_component_of_wind','v')]:
    keys.append(next(k for k in opts if k in ds))
part=int(sys.argv[1])
if part==0:
    from rasterio.io import MemoryFile
cache={}
def sample(lat,lon):
    z=np.full(lat.shape,np.nan,np.float32)
    tiles=np.floor(lat).astype(int)*1000+np.floor(lon).astype(int)
    for code in np.unique(tiles):
        south=int(np.ceil(code/1000))
        west=int(code-1000*south)
        name=f"Copernicus_DSM_COG_30_N{south:02d}_00_W{-west:03d}_00_DEM"
        sel=tiles==code
        if sel.sum()<1:continue
        if code not in cache:
            raw=get(s,f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif").content
            with MemoryFile(raw) as f,f.open() as src:
                cache[code]=(src.read(1,masked=True).filled(np.nan),~src.transform)
        a,inv=cache[code]
        col,row=inv*(lon[sel],lat[sel])
        z[sel]=a[row.astype(int).clip(0,a.shape[0]-1),col.astype(int).clip(0,a.shape[1]-1)]
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<4000
    return z





if part==0:
    sites=d.drop_duplicates(['STATION','year'])
    a=np.arange(0,360,5)*np.pi/180
    r=np.arange(250,10250,250)
    lat=sites.lat.values[:,None,None]+np.sin(a)[None,:,None]*r/111200
    lon=sites.lon.values[:,None,None]+np.cos(a)[None,:,None]*r/(111200*np.cos(np.radians(sites.lat.values[:,None,None])))
    np.savez_compressed('flow_dem.npz',idx=sites.index.values,z=sample(lat,lon))
with ThreadPoolExecutor(2) as pool:
    for t in sorted(d.slot.unique())[part::12]:
        p=d[d.slot==t]
        ids,w=mci.bilinear_corners(p.lon,p.lat)
        lon,lat=mci.col_center(ids)
        ys=ds.latitude.to_index().get_indexer(lat.ravel()).reshape(ids.shape)
        xs=ds.longitude.to_index().get_indexer(lon.ravel()%360).reshape(ids.shape)
        assert min(ys.min(),xs.min())>=0
        def read(k):
            for attempt in range(4):
                try:
                    v=ds[k].sel(time=t.to_datetime64(),hybrid=np.arange(115,138)).transpose("hybrid","latitude","longitude").values
                    return (v[:,ys,xs]*w).sum(1).T
                except Exception:
                    if attempt==3: raise
                    time.sleep(4)
        data=np.stack(list(pool.map(read,keys)))
        assert np.isfinite(data).all()
        try:
            mask,dx,dy,key=scan(t,'ACMC','BCM',p)
        except Exception as e:
            print(t,repr(e),flush=True)
            continue
        np.savez_compressed('flow'+t.strftime('%Y%m%d%H')+'.npz',idx=p.index.values,data=data,mask=mask,dx=dx,dy=dy,key=key)
        rows.append(t)
        print(t,flush=True)
assert len(rows)>=12
