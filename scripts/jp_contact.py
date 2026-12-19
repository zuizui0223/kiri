"""Fixed June-July Hokkaido pilot. UTC 00/18 = JST 09/03."""
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import pandas as pd
import rasterio
import ahi
import japan_weather_pilot as jp

out = Path("out")
out.mkdir(exist_ok=True)
jp.FIELDS = {k:v for k,v in jp.FIELDS.items() if k in
             {"surface_z","surface_p","t2m","low_base_p","low_cover"}}

def cloud(t, q, log):
    prefix = f"AHI-L2-FLDK-Clouds/{t:%Y/%m/%d/%H}00/"
    res = ahi.session().get(ahi.base,params={"list-type":2,"prefix":prefix},timeout=30)
    res.raise_for_status()
    key,size = next((e.findtext("{*}Key"),int(e.findtext("{*}Size")))
                    for e in ET.fromstring(res.content).findall("{*}Contents")
                    if "AHI-CHGT_" in e.findtext("{*}Key"))
    log["key"] = key
    with h5py.File(ahi.R(key,size),"r") as f:
        log["keys"] = list(f.keys())
        a = f["CldTopHght"]
        log["attrs"] = {k:str(v) for k,v in a.attrs.items()}
        log["quality"] = {k:str(v) for k,v in f["CloudHgtQF"].attrs.items()}
        assert a.shape == (5500,5500), a.shape
        win = np.s_[560:800,2670:2990]
        lat,lon,top,flag = [np.asarray(f[k][win],float) for k in
                            ("Latitude","Longitude","CldTopHght","CloudHgtQF")]
        top[top==a.attrs.get("_FillValue",-999)] = np.nan
        top = top*a.attrs.get("scale_factor",1)+a.attrs.get("add_offset",0)
        units = str(a.attrs.get("units","")).lower()
        if "km" in units or "kilometer" in units:
            top *= 1000
        elif "m" not in units:
            raise ValueError(units)
        for i,r in q.iterrows():
            d = 111*np.hypot(lat-r.lat,(lon-r.lon)*np.cos(np.radians(r.lat)))
            j = np.unravel_index(np.nanargmin(d),d.shape)
            q.loc[i,["offset_km","top","qf"]] = [d[j],top[j],flag[j]]

def dem(row):
    tile = f"Copernicus_DSM_COG_30_N{int(row.lat):02}_00_E{int(row.lon):03}_00_DEM"
    url = f"https://copernicus-dem-90m.s3.amazonaws.com/{tile}/{tile}.tif"
    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
            with rasterio.open(url) as src:
                return float(next(src.sample([(row.lon,row.lat)],masked=True))[0])
    except Exception as e:
        print(tile,repr(e))
        return np.nan

def slot(task):
    t,q = task
    log = {"utc":str(t)}
    tag = t.strftime("%Y%m%d%H")
    try:
        cloud(t,q,log)
        assert q.offset_km.max()<4, q.offset_km.max()
        if tag=="2024060100":
            print(log["attrs"],log["quality"])
        x = jp.sample(t,q.lon,q.lat,log)
        q["base"] = x.surface_z+29.27*x.t2m*np.log(x.surface_p/x.low_base_p)
        q["cover"] = x.low_cover
        q["grid_z"] = x.surface_z
        q["utc"] = t.isoformat()
        q.to_csv(out/f"{tag}.csv",index=False)
        print(tag,len(q),q.fog.sum(),q.top.describe().to_dict(),q.qf.value_counts().to_dict())
        return q
    except Exception as e:
        log["error"] = repr(e)
        print(tag,repr(e),str(log)[:850])
    finally:
        (out/f"{tag}.json").write_text(json.dumps(log,default=str))

def main():
    tasks = []
    for i in range(20):
        day = dt.datetime(2024,6,1,tzinfo=jp.UTC)+dt.timedelta(days=3*i)
        try:
            obs,_ = jp.observations(day)
            obs = obs[obs.lat.between(41.3,45.7)&obs.lon.between(139,146)]
            for hour in [0,18]:
                t = day+dt.timedelta(hours=hour)
                q = obs[(obs.valid-t).abs()<=pd.Timedelta(minutes=10)].copy()
                if len(q):
                    tasks.append((t,q.drop_duplicates("station").reset_index(drop=True)))
        except Exception as e:
            print(day,repr(e))
    raw = pd.concat([q for t,q in tasks])
    raw.to_csv(out/"reports.csv",index=False)
    print(raw.groupby("station").fog.agg(["size","sum"]),raw.columns)
    with ThreadPoolExecutor(6) as pool:
        sites = raw.drop_duplicates(["lon","lat"]).copy()
        sites["dem"] = list(pool.map(dem,[r for _,r in sites.iterrows()]))
        print(sites[["station","dem"]])
        frames = list(pool.map(slot,tasks))
    data = pd.concat([q for q in frames if q is not None]).merge(
        sites[["lon","lat","dem"]],on=["lon","lat"],validate="many_to_one")
    data.to_csv(out/"matched.csv",index=False)
    from jp_contact_score import run
    run(out)

if __name__ == "__main__":
    main()
