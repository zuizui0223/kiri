from pathlib import Path
import datetime as dt
import pandas as pd
"""Retrospective GFS + Japanese surface reports pilot, no synthetic data.
GFS cloud layer products are interval means, not instantaneous cloud geometry.
"""
import argparse,datetime as dt,io,json,math,pathlib,re,time,urllib.parse
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

UTC=dt.timezone.utc
S=requests.Session()
S.mount("https://",HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,
    status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
IEM="https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
GFS="https://noaa-gfs-bdp-pds.s3.amazonaws.com"
LEVELS=[1000,975,950,925,900,875,850,825,800,750,700,650,600]
FIELDS={"t2m":("TMP","2 m above ground"),"d2m":("DPT","2 m above ground"),
        "u10m":("UGRD","10 m above ground"),"v10m":("VGRD","10 m above ground"),
        "surface_p":("PRES","surface"),"surface_z":("HGT","surface"),
        "low_cover":("LCDC","low cloud layer"),
        "mid_cover":("MCDC","middle cloud layer"),"high_cover":("HCDC","high cloud layer"),
        "low_base_p":("PRES","low cloud bottom level"),"low_top_p":("PRES","low cloud top level")}
FIELDS.update({f"z{lev}":("HGT",f"{lev} mb") for lev in LEVELS})
REQUIRED={"t2m","d2m","u10m","v10m","surface_p","surface_z","low_cover","mid_cover","high_cover","low_base_p","low_top_p"}
def get(url,**kwargs):
    r=S.get(url,timeout=(15,100),**kwargs);r.raise_for_status();return r

def label(v,raw):
    """Prevailing FG/FZFG and <1 km. Ambiguous/missing observations excluded."""
    if not np.isfinite(v) or v<0 or not isinstance(raw,str):return np.nan
    tokens=raw.upper().split(" RMK")[0].split()
    if not any(re.fullmatch(r"(?:METAR|SPECI|RJ[A-Z]{2}|RO[A-Z]{2})",x) for x in tokens):return np.nan
    if any(x in {"NIL","AUTO"} for x in tokens) and not any(re.fullmatch(r"\d{4}|\d+(?:/\d+)?SM",x) for x in tokens):return np.nan
    direct=any(re.fullmatch(r"[+-]?(?:FG|FZFG)",x) for x in tokens)
    foglike=any(re.fullmatch(r"(?:[+-]|VC)?[A-Z]*FG[A-Z]*",x) for x in tokens)
    if direct and v*1609.344<1000:return 1.
    if not foglike and v*1609.344>=1000:return 0.
    return np.nan

def month_obs(day):
    p=[("network","JP_ASOS"),("data","vsby"),("data","metar"),
       ("year1",day.year),("month1",day.month),("day1",day.day)]
    nextday=(day+dt.timedelta(days=32)).replace(day=1)
    p += [("year2",nextday.year),("month2",nextday.month),("day2",nextday.day),
          ("tz","Etc/UTC"),("format","onlycomma"),("latlon","yes"),("elev","yes"),
          ("missing","M"),("report_type","3")]
    p.extend(('station',s) for s in 'RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA'.split() if s)
    r=get(IEM,params=p)
    q=pd.read_csv(io.StringIO(r.text),comment="#",na_values=["M"])
    if q.empty or not {"station","valid","lon","lat","vsby","metar"}<=set(q):raise ValueError("missing IEM data")
    q["valid"]=pd.to_datetime(q["valid"],utc=True,errors="coerce")
    for k in ["lon","lat","vsby"]:q[k]=pd.to_numeric(q[k],errors="coerce")
    q=q[q.lon.between(122,146)&q.lat.between(24,46)].dropna(subset=["valid","lat","lon"])
    q["fog"]=[label(v,m) for v,m in zip(q.vsby,q.metar)]
    return q,r.url


Path('out').mkdir(exist_ok=True)
frames=[]
for month in range(1,13):
 day=dt.datetime(2024,month,1,tzinfo=UTC)
 obs,url=month_obs(day)
 q=obs[obs.lat.between(30,34.05)&obs.lon.between(128.5,132.25)].copy()
 print(month,url,len(q),q.fog.sum(),q.valid.min(),q.valid.max())
 frames.append(q)
d=pd.concat(frames).drop_duplicates(['station','valid'])
print(d.groupby('station').agg({'lat':'mean','lon':'mean','fog':['size','sum']}))
d.to_csv('out/obs.csv.gz',index=False)
