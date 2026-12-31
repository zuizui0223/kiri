"""Kyushu-wide terrain and 2026 weather inputs. No fog observations."""
import numpy as np,pandas as pd,sys,requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import realfog17 as r,msm
out=Path('input37')
out.mkdir(exist_ok=True)
hours=np.array([t.timestamp()//3600 for t in pd.date_range('2026-05-01','2026-10-31 06:00',freq='3h') if t.hour<=6],int)
assert len(hours)==552
def upper():
    k=hours//3
    # Crop to 29.1-34.2 and 129-132.5.
    X=np.empty((552,4,8,52,29),np.float32)
    def part(job):
        v,l,c=job
        name=r.UV[[0,2,4,5][v]]
        a=r.om(f'{r.UP}{name}_{r.LEV[l]}hPa/chunk_{c}.om')
        assert a is not None,job
        q=k//80==c
        X[q,v,l]=a.reshape(253,241,80)[67:119,72:101].transpose(2,0,1)[k[q]%80]
    with ThreadPoolExecutor(9) as pool:
        list(pool.map(part,[(v,l,c) for c in np.unique(k//80) for v in range(4) for l in range(8)]))
    print('DATA upper',X.shape,np.isfinite(X).mean())
    np.savez_compressed(out/'upper.npz',x=X,hours=hours)
def surface():
    z=msm.chunk('static/HSURF.om',None).reshape(505,481)[134:237,144:201]
    A=np.empty((552,2,*z.shape),np.float32)
    def part(job):
        v,c=job
        a=msm.chunk(r.SURF[v],c)
        q=hours//114==c
        A[q,v]=a.reshape(505,481,114)[134:237,144:201].transpose(2,0,1)[hours[q]%114]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(part,[(v,c) for c in np.unique(hours//114) for v in range(2)]))
    print('DATA surface',z.shape,A.shape,np.isfinite(A).mean())
    np.savez_compressed(out/'surface.npz',s=A,z=z,hours=hours)
def terrain():
    from rasterio.transform import from_origin
    import rasterio as rio
    from rasterio.warp import reproject,Resampling
    T=from_origin(440000,3780000,100,100)
    shape=(5400,4000)
    z=np.full(shape,np.nan,np.float32)
    for i in range(29,35):
        for j in range(129,133):
            name=f'Copernicus_DSM_COG_10_N{i:02d}_00_E{j:03d}_00_DEM'
            url=f'https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif'
            for _ in range(4):
                a=requests.get(url,timeout=120)
                if a.status_code in [200,404]:break
            if a.status_code==404:continue
            a.raise_for_status()
            with rio.MemoryFile(a.content) as buf,buf.open() as src:
                reproject(rio.band(src,1),z,dst_transform=T,dst_crs='EPSG:32652',resampling=Resampling.bilinear,init_dest_nodata=False)
    print('DATA terrain',np.nanmax(z),(z>=600).sum())
    assert (z>=600).sum()>300000
    np.savez_compressed(out/'terrain.npz',z=z)
{'upper':upper,'surface':surface,'terrain':terrain}[sys.argv[1]]()
