"""Derive local terrain geometry from Copernicus DEM on AWS."""
import requests,hashlib,numpy as np,pandas as pd
from rasterio.io import MemoryFile
from rasterio.transform import xy
sites=[('C','l',45.3,22.517,1450),('C','h',45.283,22.533,2186),
       ('P','l',45.5,25.583,1093),('P','h',45.45,25.45,2509)]
sites += [('A','l',46.6,13.667,2160),('A','h',46.383,13.85,2515),
          ('S','l',50.7,15.733,820.6),('S','h',50.733,15.733,1613)]
wmo='https://wmo.int/sites/default/files/OBSERVATION_REQUIREMENTS_FOR_THE_SEE-MHEWS-A_FINAL.pdf'
refs=[(45.3004800607,22.5014903242,wmo),(45.2810049052,22.5327216473,wmo),
      (45.5062845211,25.5835057255,wmo),(45.4457927989,25.456690976,wmo),
      (46+36/60+13/3600,13+40/60+22/3600,'https://www.zamg.ac.at/gemwetter/villacheralpe/villacheralpe.htm'),
      (46.3786,13.8489,'https://www.pogodaiklimat.ru/station/14008.htm'),
      (50.6917,15.7289,'https://www.pogodaiklimat.ru/station/11643.htm'),
      (50+44/60+10/3600,15+44/60+22/3600,'https://dane.imgw.pl/data/dane_pomiarowo_obserwacyjne/dane_meteorologiczne/mapa_zawartosci_synop.pdf')]
rows=[]
for pair,north,tile in [('C',45,'022'),('P',45,'025'),('A',46,'013'),('S',50,'015')]:
    for res,code in [(90,'30'),(30,'10')]:
        name=f'Copernicus_DSM_COG_{code}_N{north}_00_E{tile}_00_DEM'
        url=f'https://copernicus-dem-{res}m.s3.amazonaws.com/{name}/{name}.tif'
        r=requests.get(url,timeout=100)
        print(url,r.status_code,flush=True)
        if r.ok:break
    r.raise_for_status()
    with MemoryFile(r.content) as mem,mem.open() as ds:
        for k,(p,level,y0,x0,z) in enumerate(sites):
          if p!=pair:continue
          y1,x1,source=refs[k]
          assert np.array_equal(np.rint(np.array([y0,x0])*4),np.rint(np.array([y1,x1])*4))
          for version,lat,lon in [('catalog',y0,x0),('reference',y1,x1)]:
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
            row=dict(version=version,source=source,move_m=111200*np.hypot(lat-y0,(lon-x0)*np.cos(np.radians(lat))),p=p,level=level,lat=lat,lon=lon,z=z,dem=h0,sx=sx,sy=sy,tpi=h0-h[dist<=3000].mean(),url=url,sha256=hashlib.sha256(r.content).hexdigest())
            az=np.degrees(np.arctan2(east,north))%360
            for k in range(16):
                m=(dist>=300)&(dist<=3000)&(abs((az-k*22.5+180)%360-180)<=11.25)
                row[f's{k}']=np.percentile((h[m]-h0)/dist[m],95)
            rows.append(row)
pd.DataFrame(rows).to_csv('terrain.csv',index=False)
