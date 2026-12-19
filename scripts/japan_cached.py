"""Cache full WorldCover and GLO90 tiles locally across workers. No record-level exports."""
import fcntl
import json
import shutil
import time
from pathlib import Path
import requests
from scripts import japan_forest as jf
from scripts import s2_cloud as sc

def cache(url):
    root=Path('scratch_maps')
    root.mkdir(exist_ok=True)
    dest=root/url.split('/')[-1]
    missing=dest.with_suffix('.missing')
    with dest.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.exists() or missing.exists(): return dest
        for i in range(4):
            try:
                with requests.get(url,stream=True,timeout=(10,60)) as r:
                    if r.status_code in (403,404):
                        missing.touch()
                        return dest
                    r.raise_for_status()
                    tmp=dest.with_suffix('.part')
                    with tmp.open('wb') as out:
                        shutil.copyfileobj(r.raw,out)
                    with jf.rio.open(tmp) as src:
                        assert src.count>=1
                    tmp.replace(dest)
                    return dest
            except Exception:
                if i==3: raise
                time.sleep(i+1)

original_open=jf.rio.open
def local_open(path,*args,**kwargs):
    if str(path).startswith(('https://esa-worldcover.', 'https://copernicus-dem-')):
        path=cache(path)
    return original_open(path,*args,**kwargs)

def worker(item):
    jf.rio.open=local_open
    for i in range(3):
        try:
            rows,audit=jf.tile(item)
            return rows,audit
        except Exception:
            if i==2: raise
            time.sleep(5)

def main():
    tiles=[]
    for page in range(1,10):
        a=jf.get(jf.API+f'runs/{jf.RUN}/artifacts?per_page=100&page={page}',headers=jf.AUTH).json()['artifacts']
        tiles += [(x['name'][7:],x['archive_download_url']) for x in a if x['name'].startswith('jp-cog-') and not x['expired']]
        if len(a)<100: break
    assert len(set(k for k,v in tiles))==149
    p,keys=jf.records()
    rows=[]; audit=[]
    with jf.ProcessPoolExecutor(4) as pool:
        for a,b in pool.map(worker,sorted(tiles)):
            rows.extend(a)
            audit.append([b[0],b[2],b[3]])
            Path('coverage.json').write_text(json.dumps(audit))
    d=jf.pd.DataFrame(rows,columns=['key','edge','cell','z','wc','land','tree']).merge(p,on='key')
    coverage=sum(x[2] for x in audit)/sum(x[1] for x in audit)
    missing=[x.stem for x in Path('scratch_maps').glob('*.missing')]
    result=dict(run=jf.RUN,gbif=keys,counts=p.species.value_counts().to_dict(),tiles=len(audit),
                wc_coverage=coverage,missing_maps=missing,columns=['n','blocks','mean','lo','hi'],
                statistics=jf.summarize(d))
    print(json.dumps(result,ensure_ascii=False))
    Path('forest_cached.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    assert coverage>.85
if __name__=='__main__': main()
