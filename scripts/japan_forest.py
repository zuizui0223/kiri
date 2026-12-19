"""Japan S2 paired tree-cover backgrounds. Only aggregate statistics leave runner."""
import os, time, tempfile, zipfile, shutil, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import requests
import rasterio as rio
from rasterio.warp import transform_bounds, reproject, Resampling
from pyproj import Transformer
from scripts import s2_cloud as sc
from scripts.s2_stewartia import SP, blocks

CONTROLS = {'Fagus crenata':'ブナ','Clethra barbinervis':'リョウブ','Quercus crispula':'ミズナラ'}
NAMES = {**SP, **CONTROLS}
RUN = 50450289907
API = 'https://api.github.com/repos/zuizui0223/kiri/actions/'
AUTH = {'Authorization':'Bearer '+os.getenv('GH_TOKEN','')}
rng = np.random.default_rng(20261219)

def get(url, **kw):
    for i in range(5):
        try:
            r = requests.get(url, timeout=120, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if i==4: raise
            time.sleep(3*(i+1))

def records():
    parts=[pd.read_csv('data/points.csv')]
    keys={}
    for name in CONTROLS:
        m=get('https://api.gbif.org/v1/species/match',params={'name':name,'kingdom':'Plantae'}).json()
        print(name,m.get('scientificName'),m.get('matchType'),m.get('usageKey'),flush=True)
        if m.get('matchType')!='EXACT' or m.get('rank')!='SPECIES':
            continue
        key=m['usageKey']
        # Query the exact name only. Never expand a synonym to its parent species.
        rows=[]
        for off in range(0,100000,300):
            a=get('https://api.gbif.org/v1/occurrence/search',
                  params=dict(taxon_key=key,country='JP',hasCoordinate='true',offset=off,limit=300)).json()
            for x in a['results']:
                if key not in (x.get('speciesKey'),x.get('taxonKey'),x.get('acceptedTaxonKey')): continue
                if x.get('occurrenceStatus') not in ('PRESENT','DETECTED') or x.get('basisOfRecord') in ('LIVING_SPECIMEN','FOSSIL_SPECIMEN'): continue
                if sc.BAD_ISSUES.intersection(x.get('issues',[])) or (x.get('establishmentMeans') or '').upper() in ('MANAGED','INTRODUCED','INVASIVE','NATURALISED','CULTIVATED'): continue
                rows.append(dict(key=x['key'],species=name,lat=x['decimalLatitude'],lon=x['decimalLongitude'],
                                 unc=x.get('coordinateUncertaintyInMeters'),dataset=x.get('datasetKey')))
            if a['endOfRecords']: break
        else: raise RuntimeError('GBIF pagination incomplete')
        keys[name]=key
        print(name,len(rows),flush=True)
        if rows: parts.append(pd.DataFrame(rows))
    assert len(parts)>=3
    p=pd.concat(parts,ignore_index=True).drop_duplicates('key')
    p.to_csv('pool.csv',index=False)
    return p,keys

def cover(crs,t,shape):
    west,south,east,north=transform_bounds(crs,4326,*rio.transform.array_bounds(*shape,t))
    a=np.zeros(shape,'uint8')
    for x in range(int(west)//3*3,int(east)+1,3):
        for y in range(int(south)//3*3,int(north)+1,3):
            url=f'https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{y:02}E{x:03}_Map.tif'
            try:
                with rio.open(url,OVERVIEW_LEVEL='NONE') as src:
                    reproject(rio.band(src,1),a,dst_transform=t,dst_crs=crs,src_nodata=0,
                              init_dest_nodata=False,resampling=Resampling.nearest)
            except rio.errors.RasterioIOError as e:
                print('WC unavailable',x,y,str(e)[:120],flush=True)
    return a

def rank(v,f):
    return ((v<f).sum()+.5*(v==f).sum())/len(v) if len(v)>=50 else np.nan

def tile(item):
    name,url=item
    p=pd.read_csv('pool.csv')
    with tempfile.TemporaryDirectory() as tmp, rio.Env(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',GDAL_HTTP_MAX_RETRY='3',GDAL_HTTP_RETRY_DELAY='2',GDAL_CACHEMAX=128000000):
        fn=Path(tmp)/'archive.zip'
        with get(url,headers=AUTH,stream=True) as res,fn.open('wb') as out:
            shutil.copyfileobj(res.raw,out)
        with zipfile.ZipFile(fn) as z:
            f=z.extract(name+'_s2cloud_20m.tif',tmp)
        with rio.open(f) as src:
            crs=src.crs
            t=src.transform*rio.Affine.scale(3)
            x,y=Transformer.from_crs(4326,crs,always_xy=True).transform(p.lon.values,p.lat.values)
            c,r=(~t)*(x,y)
            edge=np.minimum.reduce([c,r,src.width/3-c,src.height/3-r])*60
            ids=np.where(edge>=1500)[0]
            if not len(ids): return [],[name,0,0,0]
            n=src.read(src.count)
            nv=sc.block(n)
            def field(b):
                v=src.read(src.descriptions.index(b)+1)
                return sc.freq(sc.block(np.rint(np.where(v==65535,0,v).astype(float)*n/10000).astype('uint32')),nv)
            cloud=field('cloud_annual')
            snow=field('snow_annual')
        z=sc.dem_on_grid(crs,t,nv.shape)
        wc=cover(crs,t,nv.shape)
        good=(nv>=150)&(snow<.05)&(z>-50)&np.isfinite(cloud)
        report=[name,len(ids),int(good.sum()),int((good&(wc>0)).sum())]
        print(report,flush=True)
        if not good.any(): return [],report
        yy,xx=np.indices(z.shape)
        lon,lat=Transformer.from_crs(crs,4326,always_xy=True).transform(*(t*(xx+.5,yy+.5)))
        cell=np.floor(lat*4)*1440+np.floor(lon*4)
        rows=[]
        for i in ids:
            j,k=int(r[i]),int(c[i])
            if good[j,k]: rows.append([p.key.iat[i],edge[i],cell[j,k],z[j,k],cloud[j,k],wc[j,k]])
        d=pd.DataFrame(rows,columns=['key','edge','cell','z','cloud','wc'])
        out=[]
        for cid,g in d.groupby('cell'):
            m=good&(cell==cid)
            zz,ff,ww=z[m],cloud[m],wc[m]
            for a in g.itertuples():
                b=np.abs(zz-a.z)<=100
                out.append([a.key,a.edge,cid,a.z,a.wc,rank(ff[b],a.cloud),rank(ff[b&(ww==10)],a.cloud)])
        return out,report

def estimate(v,b):
    q=pd.DataFrame(dict(v=np.asarray(v),b=np.asarray(b))).dropna()
    if q.empty: return [0,0,None,None,None]
    a=q.groupby('b').v.agg(['sum','size']).to_numpy()
    ci=[None,None]
    if len(a)>=5:
        w=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=4000)
        ci=np.quantile((w@a[:,0])/(w@a[:,1]),[.025,.975]).round(5).tolist()
    return [len(q),len(a),round(float(q.v.mean()),5),*ci]

def summarize(d):
    d=d.sort_values(['edge','key']).drop_duplicates('key',keep='last')
    d=d.assign(lat3=d.lat.round(3),lon3=d.lon.round(3)).drop_duplicates(['species','lat3','lon3'])
    d['block']=blocks(d)
    d['delta']=d.tree-d.land
    stats={}
    for label,s in [('all',d),('1km',d[(d.unc>0)&(d.unc<=1000)])]:
        for sp,ja in NAMES.items():
            a=s[s.species==sp]
            m=a.dropna(subset=['tree','land'])
            f=m[m.wc==10]
            stats[label+ja]={k:estimate(u[v],u.block) for k,u,v in [
                ('original',a,'land'),('paired_land',m,'land'),('paired_tree',m,'tree'),
                ('difference',m,'delta'),('forest_sites',f,'tree')]}
        f=s[(s.wc==10)&s.tree.notna()]
        for sp,ja in SP.items():
            for control in [*CONTROLS,'pooled']:
                q=f[f.species.isin(CONTROLS)] if control=='pooled' else f[f.species==control]
                pairs=f[f.species==sp].merge(q,on='cell',suffixes=('_a','_b'))
                pairs=pairs[abs(pairs.z_a-pairs.z_b)<=100].copy()
                pairs['contrast']=pairs.tree_a-pairs.tree_b
                for mode,h in [('matched',pairs),('same_dataset',pairs[pairs.dataset_a==pairs.dataset_b])]:
                    u=h.groupby(['key_a','block_a']).contrast.mean().reset_index()
                    stats[label+ja+'-'+NAMES.get(control,control)+mode]=estimate(u.contrast,u.block_a)
    return stats

def main():
    items=[]
    for page in range(1,10):
        a=get(API+f'runs/{RUN}/artifacts?per_page=100&page={page}',headers=AUTH).json()['artifacts']
        items.extend((x['name'][7:],x['archive_download_url']) for x in a if x['name'].startswith('jp-cog-') and not x['expired'])
        if len(a)<100: break
    print('COGs',len(items),flush=True)
    assert len(set(k for k,v in items))==149
    p,keys=records()
    rows=[]; audit=[]
    with ProcessPoolExecutor(4) as pool:
        for a,b in pool.map(tile,sorted(items)):
            rows.extend(a); audit.append(b)
    assert sum(x[3] for x in audit)>0
    d=pd.DataFrame(rows,columns=['key','edge','cell','z','wc','land','tree']).merge(p,on='key')
    result=dict(run=RUN,gbif=keys,counts=p.species.value_counts().to_dict(),tiles=len(audit),
                wc_coverage=sum(x[3] for x in audit)/sum(x[2] for x in audit),
                tiles_without_dem=sum(int(x[1]>0 and not x[2]) for x in audit),
                columns=['n','blocks','mean','lo','hi'],statistics=summarize(d))
    print(json.dumps(result,ensure_ascii=False))
    Path('forest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
