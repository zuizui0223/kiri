import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
from japan_weather_pilot import IEM,get,label
from io import StringIO
sites=pd.read_csv("saturation/sites.csv")
def one(day):
    res=get(IEM,params=dict(network="JP_ASOS",station=list(sites.station),data=["vsby","metar"],
        year1=2025,month1=6,day1=1,year2=2025,month2=8,day2=1,tz="Etc/UTC",
        format="onlycomma",latlon="yes",missing="M",report_type=3))
    a=pd.read_csv(StringIO(res.text),comment="#",na_values=["M"])
    a["valid"]=pd.to_datetime(a.valid,utc=True)
    a["fog"]=[label(v,m) for v,m in zip(pd.to_numeric(a.vsby,errors="coerce"),a.metar)]
    a=a[a.station.isin(sites.station)].copy()
    a["utc"]=a.valid.dt.round("h")
    a["delta"]=(a.utc-a.valid).abs().dt.total_seconds()
    a=a[a.utc.dt.hour.isin([0,6,18]) & a.delta.le(600)]
    return a
x=one(None)
assert x.station.nunique()==10
x=x.sort_values("delta").drop_duplicates(["station","utc"]).merge(sites,on="station",suffixes=("","_ref"))
assert (x.lat-x.lat_ref).abs().max()<0.001 and (x.lon-x.lon_ref).abs().max()<0.001
x=x[x.utc.dt.month.isin([6,7])]
Path("out").mkdir(exist_ok=True)
print(x.groupby("station").fog.agg(["size","count","sum"]))
x[["station","utc","fog","delta","vsby"]].to_csv("out/labels.csv",index=False)
