"""Paired tests of local S2 cloud features conditional on regional climate and SCL snow."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import io, json, shutil, tempfile, zipfile
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
from scripts.japan_forest import API, RUN, AUTH, get
from scripts.s2_stewartia import blocks, SP, cv_logloss

def snow(args):
    tile, g, url = args
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fn=Path(tmp)/'a.zip'
                with get(url,headers=AUTH,stream=True) as r,fn.open('wb') as out:
                    shutil.copyfileobj(r.raw,out)
                with zipfile.ZipFile(fn) as z:
                    path=z.extract(tile+'_s2cloud_20m.tif',tmp)
                with rio.open(path) as f:
                    xy=Transformer.from_crs(4326,f.crs,always_xy=True).transform(g.lon.to_numpy(),g.lat.to_numpy())
                    ii=f.descriptions.index('snow_annual')+1
                    vals=[]
                    for r,c in zip(*rio.transform.rowcol(f.transform,*xy)):
                        s,n=f.read([ii,f.count],window=rio.windows.Window(int(c//3)*3,int(r//3)*3,3,3))
                        cnt=np.rint(np.where(s==65535,0,s).astype(float)*n/10000)
                        vals.append(cnt.sum()/n.sum() if n.sum() else np.nan)
                return pd.Series(vals,index=g.index)
        except Exception:
            if attempt==2: raise

def compare(x, y, b):
    sums=pd.DataFrame(dict(x=x,y=y,b=b)).groupby('b').sum().to_numpy()
    w=np.random.default_rng(20261219).multinomial(len(sums),np.full(len(sums),1/len(sums)),4000)
    ratio=100*(1-(w@sums[:,1])/(w@sums[:,0]))
    return [round(float(i),5) for i in (x.mean(),y.mean(),100*(1-y.mean()/x.mean()),*np.quantile(ratio,[.025,.975]))]

def analyze(d):
    base=['lat','lon','z60','z2','cell_mean']
    climate=['bio1','bio6','bio12','bio19']
    local=['resid60','pct1k']
    d=d.copy()
    d['z2']=d.z60**2
    d['block']=blocks(d)
    out={}
    for a,b in [('pseudocamellia','monadelpha'),('pseudocamellia','serrata'),('monadelpha','serrata')]:
        t=d[d.species.isin([a,b])].dropna(subset=base+local+climate+['snow']).reset_index(drop=True)
        y=(t.species==b).astype(int).to_numpy()
        g=t.block.to_numpy()
        result=dict(n=len(t),blocks=int(t.block.nunique()),counts=t.species.value_counts().to_dict())
        for name,features in [('prior',base),('climate',base+climate),('climate_snow',base+climate+['snow'])]:
            x=cv_logloss(t,features,y,g)
            z=cv_logloss(t,features+local,y,g)
            assert np.isfinite(x+z).all()
            result[name]=compare(x,z,g)
        out[a+'_'+b]=result
    return out

def main():
    p=pd.read_csv('data/points.csv')
    urls={}
    for page in range(1,10):
        arts=get(API+f'runs/{RUN}/artifacts?per_page=100&page={page}',headers=AUTH).json()['artifacts']
        urls.update({a['name']:a['archive_download_url'] for a in arts})
        if len(arts)<100: break
    def read(url):
        with zipfile.ZipFile(io.BytesIO(get(url,headers=AUTH).content)) as z:
            return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith('_points.csv'))))
    with ThreadPoolExecutor(5) as pool:
        e=pd.concat(pool.map(read,[url for k,url in sorted(urls.items()) if k.startswith('jp-pts-')]))
    d=p.merge(e.sort_values('edge_m').drop_duplicates('key',keep='last'),on='key')
    d=d[np.isfinite(d.f60)&np.isfinite(d.z60)]
    d=d.assign(x=d.lon.round(3),y=d.lat.round(3)).drop_duplicates(['species','x','y']).reset_index(drop=True)
    print(d.species.value_counts(),d.tile.nunique(),flush=True)
    assert len(d)>=850
    with ThreadPoolExecutor(4) as pool:
        d['snow']=pd.concat(pool.map(snow,[(k,g,urls['jp-cog-'+k]) for k,g in d.groupby('tile')]))
    assert (d.snow<.05).all()
    with zipfile.ZipFile('bio.zip') as z:
        for i in [1,6,12,19]:
            fn=next(n for n in z.namelist() if n.endswith(f'bio_{i}.tif'))
            with rio.open(z.extract(fn)) as src:
                vals=[v[0] for v in src.sample(zip(d.lon,d.lat),masked=True)]
                d['bio'+str(i)]=np.ma.asarray(vals,dtype=float).filled(np.nan)
    result=dict(columns=['baseline_loss','with_local_loss','gain_pct','lo','hi'],source_run=RUN,
                snow_mean=d.groupby('species').snow.mean().to_dict(),tests=analyze(d))
    print(json.dumps(result))
    Path('climate.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__': main()
