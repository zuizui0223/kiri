"""Station-aligned input tensors for the Kiri CNN pilot."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

def rows():
    d = pd.concat([pd.read_csv(p, dtype={"STATION":str}) for p in
                   sorted(Path("data").glob("*/surface_route_pairs.csv.gz"))], ignore_index=True)
    d["slot"] = pd.to_datetime(d.slot, utc=True)
    if d.duplicated(["STATION","slot"]).any() or set(d.slot.dt.year)!={2020,2023,2024}:
        raise ValueError("input panel keys")
    return d

def vertical(d, shard):
    import xarray as xr
    from scripts.era5_model_levels import URI, ALIASES
    from kiri.era5_physics import LEVELS, G
    from scripts.era5_station_profiles import grid_index
    ds = xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    keys = ["temperature_K","geopotential_m2_s2","total_cloud_fraction"]
    fields = [next(v for v in ALIASES[k] if v in ds) for k in keys]
    frames = []
    slots = sorted(d.slot.unique())[shard::8]
    print("planned",len(slots),fields,flush=True)
    for ts in slots:
        q = d[d.slot==ts]
        iy,ix = grid_index(q.LATITUDE,q.LONGITUDE,ds.latitude.values,ds.longitude.values)
        stamp = pd.Timestamp(ts).tz_convert(None).to_datetime64()
        z = []
        for v in fields:
            for attempt in range(3):
                try:
                    field = ds[v].sel(time=stamp,hybrid=LEVELS).transpose("hybrid","latitude","longitude")
                    z.append(field.values[:,iy,ix].T.copy())
                    break
                except Exception:
                    if attempt==2:
                        raise
                    time.sleep(2**attempt)
        t,h,c = z
        h = h/G - q.ELEVATION.to_numpy()[:,None]
        for a,col in zip([t,h,c],["era5_lowest_temperature_K","era5_lowest_height_offset_m","era5_lowest_cloud_fraction"]):
            np.testing.assert_allclose(a[:,-1],q[col],rtol=1e-5,atol=.002,equal_nan=True)
        if not (np.diff(h,axis=1)<0).all():
            raise ValueError("invalid height ordering")
        frames.append((q, np.stack([t,h,c],axis=1)))
        print(ts,len(q),flush=True)
    r = pd.concat([q for q,_ in frames])
    np.savez_compressed(f"out/profile{shard}.npz", station=np.array(r.STATION.tolist(),str),
        stamp=r.slot.dt.strftime("%Y%m%d%H").to_numpy(dtype=str),
        values=np.concatenate([v for _,v in frames]).astype("f4"))

def terrain(d):
    from concurrent.futures import ThreadPoolExecutor
    import requests
    from rasterio.io import MemoryFile
    from pyproj import Geod
    sites = d[["STATION","LATITUDE","LONGITUDE"]].drop_duplicates().reset_index(drop=True)
    if sites.STATION.duplicated().any():
        raise ValueError("multiple locations per station")
    axis = np.arange(-16,17)*90.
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
    pd.DataFrame(ledger,columns=["tile","status"]).to_csv("out/tiles.csv",index=False)
    z[(z < -500)|(z>9000)] = np.nan
    z = z.reshape(len(sites),33,33)
    print("terrain",len(z),np.isfinite(z).mean(),ledger[:2])
    np.savez_compressed("out/terrain.npz",station=np.array(sites.STATION.tolist(),str),values=z)
    if np.isfinite(z).mean()<.8:
        raise ValueError("terrain coverage")

if __name__=="__main__":
    Path("out").mkdir(exist_ok=True)
    k = int(sys.argv[1])
    if k==8:
        terrain(rows())
    else:
        vertical(rows(),k)
