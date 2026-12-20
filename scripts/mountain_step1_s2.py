"""Independent airport satellite climatology, pre-2024 only; SCL is cloud cover, not fog."""
from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
import requests
import rasterio as rio
from rasterio.windows import Window
from pyproj import Transformer

out=Path("out");out.mkdir(exist_ok=True)
air=pd.read_csv("air/sample.csv.gz")
allowed=set("RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA".split())
assert set(air.station)<=allowed
sites=air.groupby("station")[["lon","lat"]].first().sort_index()
sites=sites.iloc[int(sys.argv[1])::int(sys.argv[2])]
api="https://earth-search.aws.element84.com/v1/search"
def scenes(lon,lat):
    for coll in ["sentinel-2-c1-l2a","sentinel-2-l2a"]:
        body=dict(collections=[coll],bbox=[lon-.0001,lat-.0001,lon+.0001,lat+.0001],
                  datetime="2019-01-01T00:00:00Z/2023-12-31T23:59:59Z",limit=200)
        url=api;result=[]
        while True:
            r=requests.post(url,json=body,timeout=90);r.raise_for_status();j=r.json()
            for f in j["features"]:
                a=f["assets"].get("scl") or f["assets"].get("SCL")
                if a:result.append(dict(id=f["id"],time=f["properties"]["datetime"],href=a["href"]))
            links=[x for x in j["links"] if x["rel"]=="next"]
            if not links:break
            url=links[0]["href"];body=links[0].get("body",body)
        if result:
            d=pd.DataFrame(result).drop_duplicates("id"); d["month"]=d.time.str[:7]
            d["hash"]=d.id.map(lambda x:hashlib.sha256(x.encode()).hexdigest())
            return d.sort_values("hash").drop_duplicates("month")
    raise RuntimeError("no Sentinel scenes")
def clear_or_cloud(a):
    # Exclude thin cirrus, snow, unclassified, shadow/defective pixels.
    valid=np.isin(a,[4,5,6,8,9]);cloud=np.isin(a,[8,9])
    return valid,cloud
def sample(href,lon,lat):
    with rio.open(href) as f:
        tr=Transformer.from_crs(4326,f.crs,always_xy=True)
        x,y=tr.transform(lon,lat);r,c=f.index(x,y)
        if r<2 or c<2 or r>=f.height-2 or c>=f.width-2:raise ValueError("point outside SCL interior")
        a=f.read(1,window=Window(c-2,r-2,5,5));v,cl=clear_or_cloud(a)
        if v.sum()<15:raise ValueError("insufficient local valid coverage")
        local=cl[v].mean()
        # Systematic geographic reference points inside the same 0.25 degree ERA5 cell.
        bx=np.floor(lon*4)/4;by=np.floor(lat*4)/4
        dx=(np.arange(12)+.5)/48.
        X,Y=tr.transform(*np.meshgrid(bx+dx,by+dx))
        rr,cc=rio.transform.rowcol(f.transform,X.ravel(),Y.ravel())
        rr,cc=np.array(rr),np.array(cc)
        ok=(rr>=0)&(cc>=0)&(rr<f.height)&(cc<f.width)
        vals=np.zeros(len(rr),dtype=np.uint8)
        coords=list(zip(X.ravel()[ok],Y.ravel()[ok]))
        vals[ok]=np.array([p[0] for p in f.sample(coords)])
        v,cl=clear_or_cloud(vals)
        if v.sum()<72:raise ValueError("insufficient reference valid coverage")
        return float(local),float(cl[v].mean()),int(v.sum())
all_rows=[]
for station,q in sites.iterrows():
    d=scenes(q.lon,q.lat)
    for v in d.itertuples():
        row=dict(station=station,scene=v.id,time=v.time,status="failed")
        try:
            a,b,n=sample(v.href,q.lon,q.lat)
            row.update(status="ok",local=a,reference=b,valid=n,anomaly=a-b)
        except Exception as e:row["error"]=str(e)[:200]
        all_rows.append(row)
    print(station,len(d),sum(r["status"]=="ok" for r in all_rows if r["station"]==station),flush=True)
pd.DataFrame(all_rows).to_csv(out/"s2_ledger.csv",index=False)
