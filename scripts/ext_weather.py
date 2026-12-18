import pandas as pd,numpy as np,netCDF4 as nc,requests,sys,xml.etree.ElementTree as ET
from pyproj import Proj
from scripts.global_visibility import get,session
s=session()
base='https://noaa-goes16.s3.amazonaws.com/'
d=pd.read_csv('sites.csv',dtype={'STATION':str})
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
        edge=(ix<5)|(iy<5)|(ix>=v.shape[1]-5)|(iy>=v.shape[0]-5)
        ix=np.clip(ix,5,v.shape[1]-6)
        iy=np.clip(iy,5,v.shape[0]-6)
        grid=(ds['x'][:].data[ix[:,None]+np.arange(-5,6)]*h,ds['y'][:].data[iy[:,None]+np.arange(-5,6)]*h)
        assert np.all((ix>=5)&(iy>=5)&(ix<v.shape[1]-5)&(iy<v.shape[0]-5))
        X,Y=grid
        L,B=pr(*np.broadcast_arrays(X[:,None,:],Y[:,:,None]),inverse=True)
        dx=(L-points.lon.values[:,None,None])*111200*np.cos(np.radians(points.lat.values[:,None,None]))
        dy=(B-points.lat.values[:,None,None])*111200
        patches=np.stack([v[j-5:j+6,i-5:i+6] for i,j in zip(ix,iy)])
        patches[edge]=np.nan
        return patches,dx,dy,key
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
ts=[t for t in mci.slots([2023,2024]) if t.hour==12 or (t.hour in [9,18] and t.day<=14)]
cc=select_unique(ds,"total_cloud_fraction")
with ThreadPoolExecutor(2) as pool:
    for t in ts[part::16]:
        p=d[d.year==t.year]
        ids,w=mci.bilinear_corners(p.lon,p.lat)
        lon,lat=mci.col_center(ids)
        ys=ds.latitude.to_index().get_indexer(lat.ravel()).reshape(ids.shape)
        xs=ds.longitude.to_index().get_indexer(lon.ravel()%360).reshape(ids.shape)
        assert min(ys.min(),xs.min())>=0
        def read(k):
            for attempt in range(4):
                try:
                    v=ds[k].sel(time=t.to_datetime64(),hybrid=mci.LEVELS if k in (cc,geo) else np.arange(115,138)).transpose("hybrid","latitude","longitude").values
                    return v[:,ys,xs]
                except Exception:
                    if attempt==3: raise
                    time.sleep(4)
        profile=list(pool.map(read,keys+[cc]))
        data=np.stack([(x[-23:]*w).sum(1).T for x in profile[:-1]])
        assert np.isfinite(data).all()
        try:
            mask,dx,dy,key=scan(t,'ACMC','BCM',p)
        except Exception as e:
            print(t,repr(e),flush=True)
            continue
        np.savez_compressed('flow'+t.strftime('%Y%m%d%H')+'.npz',idx=p.index.values,h=profile[0]/9.80665,c=profile[-1],w=w,data=data,mask=mask,dx=dx,dy=dy,key=key)
        rows.append(t)
        print(t,flush=True)
assert len(rows)>=8
