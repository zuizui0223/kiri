import numpy as np, pandas as pd
from rasterio.io import MemoryFile
from scripts.global_visibility import get,session
s=session()
sites=pd.read_csv('sites.csv',dtype={'STATION':str})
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
    assert np.isfinite(z).all() and z.min()>-100 and z.max()<5000
    return z





a=np.arange(0,360,5)*np.pi/180
r=np.arange(250,10250,250)
lat=sites.lat.values[:,None,None]+np.sin(a)[None,:,None]*r/111200
lon=sites.lon.values[:,None,None]+np.cos(a)[None,:,None]*r/(111200*np.cos(np.radians(sites.lat.values[:,None,None])))
np.savez_compressed('flow_dem.npz',idx=sites.index.values,z=sample(lat,lon),dem=sample(sites.lat.values,sites.lon.values))
