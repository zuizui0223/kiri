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
def deg(a):
    return a[0]+a[1]/60+a[2]/3600
sites={n:(deg(x),deg(y),z) for n,y,x,z in [
 ('Sobo',(32,49,41),(131,20,49),1756),('Katamuki',(32,50,20),(131,28,33),1605),
 ('Kunimi',(32,32,50),(131,1,6),1739),('Ichifusa',(32,18,42),(131,6,4),1721),
 ('Eshiro_Tsuno',(32,22,14),(131,4,34),1607),('Morotsuka',(32,38,5),(131,17,15),1342),
 ('Okue',(32,44,16),(131,30,47),1644) ]}
def layer(k):
    return rio.open(next(Path("rc").rglob("*rc2_"+k+".tif")))
bounds={}
base=[]
with layer("fog_by_hour_may-oct") as f, layer("method") as m:
    for n,(x,y,z) in sites.items():
        i,j=f.index(x,y)
        bounds[n]=(*f.xy(i,j,offset="ll"),*f.xy(i,j,offset="ur"))
        v=next(f.sample([(x,y)]))[[3,4]]
        assert max(v)<=10000
        base.append(dict(site=n,lon=x,lat=y,z=z,method=int(next(m.sample([(x,y)]))[0]),fog09=v[0]/100,fog12=v[1]/100))
base=pd.DataFrame(base).set_index("site")
base.to_csv(out/"base.csv")
print(base,flush=True)
s=requests.Session()
s.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,502,503,504])))
scenes={}
for year in [2023,2024,2025]:
    for month in range(5,11):
        args=dict(collections="sentinel-2-l2a",bbox="131.01,32.30,131.53,32.85",
            datetime=f"{year}-{month:02d}-01T00:00:00Z/{year}-{month+1:02d}-01T00:00:00Z",limit=200)
        r=s.get("https://earth-search.aws.element84.com/v1/search",params=args,timeout=60)
        r.raise_for_status()
        features=r.json()["features"]
        assert len(features)<200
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
common=a.pivot(index="date",columns="site",values="cloud").reindex(columns=sites).dropna()
print("common",len(common))
assert len(common)>0
def balanced(x):
    return x.groupby(x.index.str[:7]).mean().mean()
b=base.copy()
b["common_days"]=len(common)
b["months"]=common.index.str[:7].nunique()
for field in ["cloud","dense","unclassified","snow"]:
    t=a.pivot(index="date",columns="site",values=field).loc[common.index]
    b[field]=balanced(t)
for y in ["2023","2024","2025"]:
    b[y]=balanced(common.loc[common.index.str.startswith(y)])
b.to_csv(out/"summary.csv")
print(b.to_string())
pairs=[]
for i,j in itertools.combinations(sites,2):
    if abs(sites[i][2]-sites[j][2])>50:continue
    pairs.append(dict(a=i,b=j,dz=sites[i][2]-sites[j][2],**{c:b.loc[i,c]-b.loc[j,c] for c in ["fog09","fog12","cloud","dense","2023","2024","2025"]}))
pd.DataFrame(pairs).to_csv(out/"pairs.csv",index=False)
