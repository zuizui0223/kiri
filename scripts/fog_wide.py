"""Wide windows for rotated 65-cell patches with interpolation margin."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scripts.fog_tensors import rows

def terrain(d, shard):
    from concurrent.futures import ThreadPoolExecutor
    import requests
    from rasterio.io import MemoryFile
    from pyproj import Geod
    sites = d[["STATION","LATITUDE","LONGITUDE"]].drop_duplicates().reset_index(drop=True)
    if sites.STATION.duplicated().any():
        raise ValueError("multiple locations per station")
    sites = sites.sort_values(["LONGITUDE","LATITUDE","STATION"]).iloc[shard::4]
    axis = np.arange(-48,49)*90.
    x,y = np.meshgrid(axis,-axis)
    az = np.rad2deg(np.arctan2(x,y)).ravel()
    r = np.hypot(x,y).ravel()
    geod = Geod(ellps="WGS84")
    xy = [geod.fwd(np.full_like(r,q.LONGITUDE),np.full_like(r,q.LATITUDE),az,r)[:2]
          for q in sites.itertuples()]
    lon,lat = np.stack(xy).transpose(1,0,2).reshape(2,-1)
    z = np.full(len(lon),np.nan,"f4")
    groups = pd.DataFrame(dict(w=np.floor(lon).astype(int),s=np.floor(lat).astype(int))).groupby(["w","s"]).indices
    def tile(item):
        (w,s),ind = item
        name = f"Copernicus_DSM_COG_30_{'N' if s>=0 else 'S'}{abs(s):02d}_00_{'E' if w>=0 else 'W'}{abs(w):03d}_00_DEM"
        url = f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif"
        for attempt in range(3):
            try:
                a = requests.get(url,timeout=30)
                if a.status_code==404:
                    return [name,"missing"]
                a.raise_for_status()
                with MemoryFile(a.content) as f, f.open() as src:
                    if src.crs.to_epsg()!=4326:
                        raise ValueError("unexpected CRS")
                    col,row = ~src.transform * (lon[ind],lat[ind])
                    i,j = np.floor(row).astype(int),np.floor(col).astype(int)
                    ok = (i>=0)&(j>=0)&(i<src.height)&(j<src.width)
                    z[ind[ok]] = src.read(1,masked=True)[i[ok],j[ok]].filled(np.nan)
                return [name,"ok"]
            except Exception as e:
                if attempt==2:
                    return [name,str(e)]
                time.sleep(2**attempt)
    with ThreadPoolExecutor(6) as pool:
        ledger = list(pool.map(tile,groups.items()))
    pd.DataFrame(ledger,columns=["tile","status"]).to_csv(f"out/tiles{shard}.csv",index=False)
    z[(z < -500)|(z>9000)] = np.nan
    z = z.reshape(len(sites),97,97)
    print("terrain",len(z),np.isfinite(z).mean(),ledger[:2])
    np.savez_compressed(f"out/wide{shard}.npz",station=np.array(sites.STATION.tolist(),str),values=z)
    if np.isfinite(z).mean()<.8:
        raise ValueError("terrain coverage")

if __name__=="__main__":
    Path("out").mkdir(exist_ok=True)
    terrain(rows(),int(sys.argv[1]))
