"""Derive local terrain geometry from Copernicus DEM on AWS."""
import requests,hashlib,numpy as np,pandas as pd
from rasterio.io import MemoryFile
from rasterio.transform import xy
sites=[('C','l',45.3,22.517,1450),('C','h',45.283,22.533,2186),
       ('P','l',45.5,25.583,1093),('P','h',45.45,25.45,2509)]
rows=[]
for pair in ['C','P']:
    tile='022' if pair=='C' else '025'
    for res,code in [(90,'30'),(30,'10')]:
        name=f'Copernicus_DSM_COG_{code}_N45_00_E{tile}_00_DEM'
        url=f'https://copernicus-dem-{res}m.s3.amazonaws.com/{name}/{name}.tif'
        r=requests.get(url,timeout=100)
        print(url,r.status_code,flush=True)
        if r.ok:break
    r.raise_for_status()
    with MemoryFile(r.content) as mem,mem.open() as ds:
        for p,level,lat,lon,z in sites:
            if p!=pair:continue
            i,j=ds.index(lon,lat)
            n=180 if res==30 else 65
            win=((i-n,i+n+1),(j-n,j+n+1))
            h=ds.read(1,window=win,masked=True).astype(float).filled(np.nan)
            t=ds.window_transform(win)
            y,x=np.indices(h.shape)
            east=(t.c+(x+.5)*t.a-lon)*111200*np.cos(np.radians(lat))
            north=(t.f+(y+.5)*t.e-lat)*111200
            dist=np.hypot(east,north)
            assert np.isfinite(h[dist<=3000]).all()
            local=dist<=1000
            sx,sy,_=np.linalg.lstsq(np.c_[east[local],north[local],np.ones(local.sum())],h[local],rcond=None)[0]
            h0=h[n,n]
            row=dict(p=p,level=level,lat=lat,lon=lon,z=z,dem=h0,sx=sx,sy=sy,tpi=h0-h[dist<=3000].mean(),url=url,sha256=hashlib.sha256(r.content).hexdigest())
            az=np.degrees(np.arctan2(east,north))%360
            for k in range(16):
                m=(dist>=300)&(dist<=3000)&(abs((az-k*22.5+180)%360-180)<=11.25)
                row[f's{k}']=np.percentile((h[m]-h0)/dist[m],95)
            rows.append(row)
pd.DataFrame(rows).to_csv('terrain.csv',index=False)
