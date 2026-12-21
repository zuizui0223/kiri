"""Japan Stewartia forest-only cloud increment; export aggregate summaries only."""
import itertools
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve
from pyproj import Transformer
from scripts import japan_cached as jc, japan_forest as jf, japan_climate as climate
from scripts.s2_stewartia import SP, blocks, cv_logloss

RADIUS = 16   # 16 x 60 m = 960 m, circular
BASE = ['lat','lon','z','z2','coarse','bio1','bio6','bio12','bio19','snow']
LOCAL = ['forest_rank']

def forest_smooth(cloud, forest, radius=RADIUS):
    valid = forest & np.isfinite(cloud)
    y,x = np.ogrid[-radius:radius+1, -radius:radius+1]
    kernel = (x*x+y*y <= radius*radius).astype('float32')
    count = np.rint(fftconvolve(valid.astype('float32'),kernel,mode='same')).astype('int16')
    total = fftconvolve(np.where(valid,cloud,0).astype('float32'),kernel,mode='same')
    avg = np.divide(total,count,out=np.full(cloud.shape,np.nan,dtype='float32'),where=count>0)
    return avg,count

def tile(item):
    name,url = item
    p = pd.read_csv('data/points.csv')
    jf.rio.open = jc.local_open
    with tempfile.TemporaryDirectory() as tmp, jf.rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_CACHEMAX=128000000):
        fn = Path(tmp)/'archive.zip'
        with jf.get(url,headers=jf.AUTH,stream=True) as res,fn.open('wb') as out:
            shutil.copyfileobj(res.raw,out)
        with zipfile.ZipFile(fn) as zf:
            f = zf.extract(name+'_s2cloud_20m.tif',tmp)
        with jf.rio.open(f) as src:
            crs = src.crs
            t = src.transform*jf.rio.Affine.scale(3)
            fw = Transformer.from_crs(4326,crs,always_xy=True)
            c,r = (~t)*fw.transform(p.lon.values,p.lat.values)
            edge = np.minimum.reduce([c,r,src.width/3-c,src.height/3-r])*60
            ids = np.flatnonzero(edge>=1500)
            if not len(ids): return [], [name,0,0,0]
            n = src.read(src.count)
            nv = jf.sc.block(n)
            def field(b):
                v = src.read(src.descriptions.index(b)+1)
                return jf.sc.freq(jf.sc.block(np.rint(np.where(v==65535,0,v).astype(float)*n/10000).astype('uint32')),nv)
            cloud,snow = field('cloud_annual'),field('snow_annual')
        dem = jf.sc.dem_on_grid(crs,t,nv.shape)
        wc = jf.cover(crs,t,nv.shape)
        valid = (nv>=150)&(snow<.05)&(dem>-50)&np.isfinite(cloud)
        forest = valid & (wc==10)
        if not forest.any(): return [], [name,len(ids),int(valid.sum()),0]
        smooth, support = forest_smooth(cloud,forest)
        eligible = forest & (support>=50)
        xx,yy = np.meshgrid(np.arange(dem.shape[1]),np.arange(dem.shape[0]))
        lon,lat = Transformer.from_crs(crs,4326,always_xy=True).transform(*(t*(xx+.5,yy+.5)))
        cell = np.floor(lat*4).astype('int32')*1440+np.floor(lon*4).astype('int32')
        out = []
        for cid in np.unique(cell[r[ids].astype(int),c[ids].astype(int)]):
            m = eligible & (cell==cid)
            if not m.any(): continue
            zz,ff = dem[m],smooth[m]
            coarse = float(cloud[m].mean())
            for i in ids:
                j,k = int(r[i]),int(c[i])
                if not eligible[j,k] or cell[j,k]!=cid: continue
                bg = ff[abs(zz-dem[j,k])<=100]
                rank = jf.rank(bg,smooth[j,k])
                out.append([int(p.key.iat[i]),float(edge[i]),float(dem[j,k]),float(snow[j,k]),coarse,float(rank)])
        return out,[name,len(ids),int(valid.sum()),int((valid&(wc>0)).sum())]

def tile_with_retry(item):
    for attempt in range(3):
        try:
            return tile(item)
        except (OSError, jf.requests.RequestException, zipfile.BadZipFile):
            if attempt == 2:
                raise
            time.sleep(5 * (attempt+1))

def score_pair(d,a,b,km):
    t = d[d.species.isin([a,b])].replace([np.inf,-np.inf],np.nan).copy()
    t['z2'] = t.z**2
    t = t.dropna(subset=BASE+LOCAL).reset_index(drop=True)
    g = blocks(t,km=km)
    counts = {sp:int((t.species==sp).sum()) for sp in (a,b)}
    support = {sp:int(np.unique(g[t.species==sp]).size) for sp in (a,b)}
    result = dict(n=len(t),counts=counts,blocks=int(len(np.unique(g))),class_blocks=support)
    if min(counts.values())<15 or min(support.values())<5 or result['blocks']<10:
        return {**result,'status':'insufficient_support'}
    y = (t.species==b).astype(int).to_numpy()
    loss0,loss1 = [cv_logloss(t,f,y,g) for f in (BASE,BASE+LOCAL)]
    assert np.isfinite(loss0+loss1).all()
    return {**result,'status':'scored','loss_gain_interval':climate.compare(loss0,loss1,g)}

def main():
    urls = {}
    for page in range(1,10):
        arts = jf.get(jf.API+f'runs/{jf.RUN}/artifacts?per_page=100&page={page}',headers=jf.AUTH).json()['artifacts']
        urls.update({x['name']:x['archive_download_url'] for x in arts if not x['expired']})
        if len(arts)<100: break
    cog = {k[7:]:v for k,v in urls.items() if k.startswith('jp-cog-')}
    assert len(cog)==149
    todo = sorted(cog.items())
    rows,audit = [],[]
    with jf.ProcessPoolExecutor(4) as pool:
        for new,receipt in pool.map(tile_with_retry,todo):
            rows.extend(new); audit.append(receipt)
            print(receipt,flush=True)
    p = pd.read_csv('data/points.csv')
    d = pd.DataFrame(rows,columns=['key','edge','z','snow','coarse','forest_rank'])
    d = d.sort_values(['edge','key']).drop_duplicates('key',keep='last').merge(p,on='key')
    d = d.sort_values(['edge','key'],ascending=[False,True]).assign(lat3=d.lat.round(3),lon3=d.lon.round(3))
    d = d.drop_duplicates(['species','lat3','lon3']).reset_index(drop=True)
    if d.empty: raise RuntimeError('No tree-covered Stewartia points')
    # This is the same WorldClim climatology and SCL snow proxy as the earlier all-land run.
    with zipfile.ZipFile('bio.zip') as zf,tempfile.TemporaryDirectory() as tmp:
        for i in (1,6,12,19):
            name = next(k for k in zf.namelist() if k.endswith(f'bio_{i}.tif'))
            with jf.rio.open(zf.extract(name,tmp)) as src:
                sampled = list(src.sample(zip(d.lon,d.lat),masked=True))
                d[f'bio{i}'] = [float(a[0]) if not np.ma.is_masked(a[0]) else np.nan for a in sampled]
    rankable = d[np.isfinite(d.forest_rank)]
    panels = {'all':rankable,'unc_le_1km':rankable[(rankable.unc>0)&(rankable.unc<=1000)]}
    result = dict(source_run=jf.RUN,tiles=len(audit),tiles_with_sites=sum(x[1]>0 for x in audit),
                  worldcover_coverage=sum(x[3] for x in audit)/max(1,sum(x[2] for x in audit)),
                  target_forest_counts=d.species.value_counts().to_dict(),
                  rankable_counts=rankable.species.value_counts().to_dict(),
                  columns=['baseline_loss','with_cloud_loss','gain_pct','lo','hi'],panels={})
    for name,e in panels.items():
        g = blocks(e,50)
        result['panels'][name] = dict(
            ranks={sp:jf.estimate(e.loc[e.species==sp,'forest_rank'],g[e.species==sp]) for sp in SP},
            paired_cv={str(km):{a+'__'+b:score_pair(e,a,b,km) for a,b in itertools.combinations(SP,2)}
                       for km in (50,100)})
    result['coverage_pass'] = result['worldcover_coverage'] >= .85
    Path('forest_climate.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
