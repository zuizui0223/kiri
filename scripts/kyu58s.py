"""Public optical cloud screening. No ground visibility labels or map edits."""
import datetime as dt
import itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import rasterio as rio
from rasterio.warp import transform_bounds
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

out=Path("out")
out.mkdir(exist_ok=True)
g=pd.read_csv('docs/kyu55/pixels.csv')[['site','i','j','pixel']].set_index('pixel')
sites={k:(122+(r.j+.5)*.005,46-(r.i+.5)*.005,0) for k,r in g.iterrows()}
bounds={k:(x-.0025,y-.0025,x+.0025,y+.0025) for k,(x,y,_) in sites.items()}
s=requests.Session()
s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,502,503,504])))
scenes={}
for year in [2023]:
    for month in range(5,11):
        args=dict(collections="sentinel-2-l2a",bbox="130.30,30.20,131.45,33.25",
            datetime=f"{year}-{month:02d}-01T00:00:00Z/{year}-{month+1:02d}-01T00:00:00Z",limit=500)
        r=s.get("https://earth-search.aws.element84.com/v1/search",params=args,timeout=60)
        r.raise_for_status()
        features=r.json()["features"]
        assert len(features)<500
        for item in features:
            a=item["assets"].get("scl")
            if not a: continue
            stamp=item["properties"]["datetime"]
            if stamp[5:7]!=f"{month:02d}":continue
            scenes.setdefault(stamp[:10],[]).append((item["id"],stamp,item["bbox"],a["href"]))
print("dates",len(scenes),flush=True)
def sample(day):
    records={}
    errors=[]
    for name,stamp,bbox,url in sorted(scenes[day],reverse=True):
        use=[k for k,(x,y,_) in sites.items() if k not in records and bbox[0]<=x<=bbox[2] and bbox[1]<=y<=bbox[3]]
        if not use:continue
        if url.startswith("s3://"):
            b,path=url[5:].split("/",1)
            url=f"https://{b}.s3.us-west-2.amazonaws.com/{path}"
        try:
            with rio.open(url) as f:
                for k in use:
                    w=f.window(*transform_bounds(4326,f.crs,*bounds[k])).round_offsets().round_lengths()
                    a=f.read(1,window=w)
                    ok=np.isin(a,[2,3,4,5,6,7,8,9,10,11])
                    if ok.sum()<.95*w.height*w.width:continue
                    h=dt.datetime.fromisoformat(stamp.replace('Z','+00:00'))+dt.timedelta(hours=9)
                    assert 9<=h.hour<12
                    records[k]=dict(site=k,date=day,scene=name,jst=h.strftime("%H:%M:%S"),
                        cloud=100*np.isin(a[ok],[8,9,10]).mean(),dense=100*(a[ok]==9).mean(),
                        unclassified=100*(a[ok]==7).mean(),snow=100*(a[ok]==11).mean())
        except Exception as e:
            errors.append((name,str(e)[:160]))
    return list(records.values()),errors
with rio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="2",GDAL_HTTP_RETRY_DELAY="1",AWS_NO_SIGN_REQUEST="YES"),ThreadPoolExecutor(5) as pool:
    results=list(pool.map(sample,sorted(scenes)))
err=[e for _,ee in results for e in ee]
print("errors",len(err),err[:2])
pd.DataFrame(err,columns=["scene","error"]).to_csv(out/"errors.csv",index=False)
a=pd.DataFrame([r for rr,_ in results for r in rr])
a.to_csv(out/"samples.csv",index=False)

for site,w in g.groupby('site'):
    x=a.pivot(index='date',columns='site',values='cloud').reindex(columns=w.index).dropna()
    print(site,len(x))
    assert x.index.str[:7].nunique()==6
    g.loc[w.index,'s2']=x.groupby(x.index.str[:7]).mean().mean()/100
    g.loc[w.index,'days']=len(x)
g.to_csv(out/'s2.csv')
