"""Windward GLO-90 profiles for a fixed observation plan, without weather labels.

Signed coordinates are EPSG:4326. The point-registered tile contains its north
and west edges. Interpolate each latitude row at its own actual zonal spacing
before blending across latitude, including neighboring tiles at seams. Missing
tiles, masks and unsupported heights propagate to NaN. DSM zero remains zero.
"""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import numpy as np
import rasterio as rio

BEARINGS = np.arange(16)*22.5
DISTANCE = np.arange(5000, -1, -100)


def coordinates(lon, lat):
    from pyproj import Geod
    b, d = np.meshgrid(BEARINGS, DISTANCE, indexing='ij')
    x, y, _ = Geod(ellps='WGS84').fwd(np.full(b.shape, lon, float),
                                      np.full(b.shape, lat, float), b, d)
    x[:, -1], y[:, -1] = lon, lat
    return x, y


def url(w,s):
    name = f"Copernicus_DSM_COG_30_{'N' if s>=0 else 'S'}{abs(s):02d}_00_{'E' if w>=0 else 'W'}{abs(w):03d}_00_DEM"
    return f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif"


def read_tile(content,w,s):
    with rio.io.MemoryFile(content) as mem, mem.open() as ds:
        if ds.crs != rio.crs.CRS.from_epsg(4326) or ds.height != 1200 or ds.count != 1:
            raise ValueError('Unexpected GLO-90 tile')
        x,y = ds.xy(0,0)
        np.testing.assert_allclose([x,y,ds.transform.a,ds.transform.e,ds.transform.b,ds.transform.d],
                                   [w,s+1,1/ds.width,-1/1200,0,0],atol=1e-9,rtol=0)
        z = ds.read(1,masked=True).astype('f4').filled(np.nan)
        z[(z < -500) | (z >= 9000) | ~np.isfinite(z)] = np.nan
        return z


def fetch(pair):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    w,s = map(int,pair)
    rec = dict(west=w,south=s,url=url(w,s))
    try:
        with requests.Session() as session:
            session.mount('https://',HTTPAdapter(max_retries=Retry(
                total=3,backoff_factor=.5,status_forcelist=(429,500,502,503,504))))
            response = session.get(rec['url'],timeout=(12,60))
            response.raise_for_status()
            z = read_tile(response.content,w,s)
            rec.update(sha256=hashlib.sha256(response.content).hexdigest(),
                       status='ok',columns=z.shape[1])
            return z,rec
    except (requests.RequestException,rio.errors.RasterioError,ValueError,AssertionError) as exc:
        rec.update(status='unavailable',error=str(exc)[:350])
        return None,rec


def bilinear(lon,lat,get):
    """get(west,south) returns the point raster or None for unavailable tiles."""
    if not (lon.shape==lat.shape and np.isfinite(lon+lat).all() and np.all(abs(lat)<=90)):
        raise ValueError('Invalid coordinates')
    x = (lon.ravel()+180)%360-180
    w = np.floor(x).astype(int)
    row = (90.-lat.ravel())*1200
    row = np.where(abs(row-np.rint(row))<1e-8,np.rint(row),row)
    r0 = np.floor(row).astype(int)
    result = np.zeros(x.shape)
    for delta,weight in [(0,1-(row-r0)),(1,row-r0)]:
        r = r0+delta
        south = 89-r//1200
        for ww,ss in set(zip(w,south)):
            idx = np.flatnonzero((w==ww)&(south==ss)&(weight>0))
            if not len(idx):
                continue
            z = get(int(ww),int(ss)) if -90<=ss<=89 else None
            if z is None:
                result[idx] = np.nan
                continue
            width = z.shape[1]
            jj = (x[idx]-ww)*width
            jj = np.where(abs(jj-np.rint(jj))<1e-8,np.rint(jj),jj)
            aa = np.floor(jj).astype(int)
            for k,fw in [(0,1-(jj-aa)),(1,jj-aa)]:
                for east in (False,True):
                    ix = np.flatnonzero((fw>0)&(((aa+k)>=width)==east))
                    if not len(ix):
                        continue
                    dest = idx[ix]
                    tile = get((int(ww)+181)%360-180,int(ss)) if east else z
                    if tile is None:
                        result[dest] = np.nan
                    else:
                        if tile.shape != z.shape:
                            raise ValueError('Inconsistent east neighbor')
                        result[dest] += weight[dest]*fw[ix]*tile[r[dest]%1200,(aa[ix]+k)%width]
    return result.reshape(lon.shape)


def diagnostic(z,elevation):
    if z.shape!=(16,51) or not np.allclose(z[:,-1],z[0,-1],equal_nan=True):
        raise ValueError('Station point disagreement')
    # 50 nodes on each ray, plus the common endpoint exactly once.
    pts = np.r_[z[:,:-1].ravel(),z[0,-1]]
    valid = np.isfinite(pts)
    lo,hi = np.quantile(pts[valid],[.1,.9]) if valid.any() else (np.nan,np.nan)
    return dict(center_m=z[0,-1],center_ok=abs(z[0,-1]-elevation)<=100.,
                relief_m=hi-lo,maxmin_m=np.ptp(pts[valid]) if valid.any() else np.nan,
                valid_share=valid.mean(),complete=valid.all())


def run(file,out,shard,nshards):
    if not 0<=shard<nshards:
        raise ValueError('Invalid shard')
    out.mkdir(parents=True,exist_ok=True)
    with file.open() as fh:
        records=list(csv.DictReader(fh))
    ids=[r['station'] for r in records]
    if len(set(ids))!=len(ids) or not all(re.fullmatch(r'[A-Za-z0-9_-]+',sid) for sid in ids):
        raise ValueError('Invalid or duplicated station')
    jobs=[]
    tiles=set()
    for rec in records[shard::nshards]:
        lon,lat,h=[float(rec[k]) for k in ['lon','lat','elevation_m']]
        if not (-180<=lon<=180 and -90<lat<90 and np.isfinite(h)):
            raise ValueError(rec['station'])
        x,y=coordinates(lon,lat)
        jobs.append((rec['station'],lon,lat,h,x,y))
        tiles.update(zip(np.floor((x.ravel()+180)%360-180).astype(int),
                         np.floor(y.ravel()).astype(int)))
    ledger=[]
    cache={}
    def get(w,s):
        if (w,s) not in cache:
            z,rec=fetch((w,s))
            ledger.append(rec)
            cache[w,s]=z
        return cache[w,s]
    supported=0
    with ThreadPoolExecutor(max_workers=4) as pool:
        for pair,(z,rec) in zip(sorted(tiles),pool.map(fetch,sorted(tiles))):
            ledger.append(rec)
            cache[pair]=z
    for station,lon,lat,h,x,y in jobs:
        z=bilinear(x,y,get)
        metrics=diagnostic(z,h)
        supported+=int(metrics['complete'] and metrics['center_ok'])
        np.savez_compressed(out/(station+'.npz'),station=station,lon=lon,lat=lat,
                            elevation_m=h,z=z,bearing=BEARINGS,distance_m=DISTANCE,**metrics)
        print(station,metrics['valid_share'],metrics['center_m'],metrics['relief_m'],flush=True)
    (out/f'ledger_{shard}.json').write_text(json.dumps(ledger,indent=2)+'\n')
    print(f'{supported}/{len(jobs)} stations with complete profiles and center agreement')
    if jobs and not any(r['status']=='ok' for r in ledger):
        raise RuntimeError('All GLO-90 requests failed')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('file',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--nshards',type=int,default=1)
    run(**vars(ap.parse_args()))
