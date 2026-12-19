import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
sys.path.insert(0,"scripts")
from japan_weather_pilot import observations
sites=pd.read_csv("saturation/sites.csv")
def one(day):
    a,url=observations(day.to_pydatetime())
    a=a[a.station.isin(sites.station)].copy()
    a["utc"]=a.valid.dt.round("h")
    a["delta"]=(a.utc-a.valid).abs().dt.total_seconds()
    a=a[a.utc.dt.hour.isin([0,6,18]) & a.delta.le(600)]
    return a
with ThreadPoolExecutor(3) as pool:
    x=pd.concat(pool.map(one,pd.date_range("2025-06-01",periods=61,tz="UTC")))
x=x.sort_values("delta").drop_duplicates(["station","utc"]).merge(sites,on="station",suffixes=("","_ref"))
assert (x.lat-x.lat_ref).abs().max()<0.001 and (x.lon-x.lon_ref).abs().max()<0.001
x=x[x.utc.dt.month.isin([6,7])]
Path("out").mkdir(exist_ok=True)
print(x.groupby("station").fog.agg(["size","count","sum"]))
x[["station","utc","fog","delta","vsby"]].to_csv("out/labels.csv",index=False)
