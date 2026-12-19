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

def observations(day,nextday):
    p=[("network","JP_ASOS"),("data","vsby"),("data","metar"),
       ("year1",day.year),("month1",day.month),("day1",day.day)]

    p += [("year2",nextday.year),("month2",nextday.month),("day2",nextday.day),
          ("tz","Etc/UTC"),("format","onlycomma"),("latlon","yes"),("elev","yes"),
          ("missing","M"),("report_type","3")]
    r=get(IEM,params=p)
    q=pd.read_csv(io.StringIO(r.text),comment="#",na_values=["M"])
    if q.empty or not {"station","valid","lon","lat","vsby","metar"}<=set(q):raise ValueError("missing IEM data")
    q["valid"]=pd.to_datetime(q["valid"],utc=True,errors="coerce")
    for k in ["lon","lat","vsby"]:q[k]=pd.to_numeric(q[k],errors="coerce")
    q=q[q.lon.between(122,146)&q.lat.between(24,46)].dropna(subset=["valid","lat","lon"])
    q["fog"]=[label(v,m) for v,m in zip(q.vsby,q.metar)]
    return q,r.url


import concurrent.futures as cf,os
os.makedirs('out',exist_ok=True)
def read(m):
 start=pd.Timestamp(2025,m,1);end=start+pd.offsets.MonthBegin()
 a=start-pd.Timedelta(days=1)
 parts=[]
 while a<end:
  b=min(a+pd.Timedelta(days=1),end)
  for k in range(4):
   try:
    q,_=observations(a,b);break
   except Exception:
    if k==3:raise
    time.sleep(3)
  parts.append(q)
  a=b
 d=pd.concat(parts,ignore_index=True)
 d['utc']=d.valid.dt.round('h')
 d['gap']=(d.utc-d.valid).abs().dt.total_seconds()
 d['jst']=d.utc.dt.tz_convert('Asia/Tokyo')
 d=d[(d.jst.dt.month==m)&(d.jst.dt.year==2025)&(d.gap<=600)]
 d=d.sort_values(['gap','valid']).drop_duplicates(['station','utc'])
 print(m,len(d),d.station.nunique(),d.fog.sum())
 return d[['station','utc','lat','lon','elevation','fog']]
with cf.ThreadPoolExecutor(4) as p:
 d=pd.concat(p.map(read,range(1,13)))
assert not d.duplicated(['station','utc']).any()
print(d.groupby('station').agg({'lat':'median','lon':'median','fog':['size','count','sum']}).to_string())
d.to_csv('out/obs.csv.gz',index=False)
