"""V0.7 globally stratified historical ISD observation audit.
No weather-based site selection; labels are visibility-defined fog, not liquid occupancy.
"""
import argparse, concurrent.futures, hashlib, io, json, pathlib, re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
BASE="https://noaa-global-hourly-pds.s3.amazonaws.com"
HISTORY="https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv"
YEAR=2024
QC={"0","1","4","5"}
ROUTINE={"FM-12","FM-15"}  # synoptic land and routine aviation reports, not SPECI
MW_POS=set(range(42,50)); MW_AMBIG={11,12,28,40,41}
AW_POS={30,32,33,34,35}; AW_AMBIG={20,31}

def session():
    s=requests.Session();s.mount("https://",HTTPAdapter(max_retries=Retry(total=2,backoff_factor=.5,status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
    return s
def get(s,url,**kw):
    r=s.get(url,timeout=(15,90),**kw);r.raise_for_status();return r
def code(raw):
    a=str(raw).split(",")
    if len(a)<2 or a[1] not in QC or not a[0].isdigit():return None
    v=int(a[0]);return v if 0<=v<99 else None
def visibility(raw):
    a=str(raw).split(",")
    if len(a)<2 or a[1] not in QC or not a[0].isdigit():return np.nan
    v=int(a[0]);return float(v) if 0<=v<=160000 else np.nan
def fog(v,mw,aw):
    if not np.isfinite(v):return np.nan
    pos=bool(set(mw)&MW_POS or set(aw)&AW_POS)
    amb=bool(set(mw)&MW_AMBIG or set(aw)&AW_AMBIG)
    if pos and not amb and v<1000:return 1.
    if not pos and not amb and v>=1000:return 0.
    return np.nan

def rank(s):return hashlib.sha256(("kiri-v07:"+str(s)).encode()).hexdigest()
def inventory(s):
    keys=[];token=None
    for page in range(100):
        params={"list-type":"2","prefix":f"{YEAR}/","max-keys":"1000"}
        if token:params["continuation-token"]=token
        root=ET.fromstring(get(s,BASE,params=params).content)
        keys += [x.text for x in root.findall(".//{*}Key") if re.fullmatch(r"2024/\d{11}\.csv",x.text or "")]
        token=root.findtext(".//{*}NextContinuationToken")
        if not token:break
    else:raise RuntimeError("inventory pagination cap")
    if not keys:raise RuntimeError("no ISD CSV station-years")
    return sorted(set(keys))
def choose(s,keys):
    ids={k.split("/")[-1].split(".")[0]:k for k in keys}
    try:
        h=pd.read_csv(io.StringIO(get(s,HISTORY).text),dtype=str)
        req={"USAF","WBAN","LAT","LON","BEGIN","END"}
        if not req<=set(h):raise ValueError("history not CSV")
        h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
        for v in ["LAT","LON","BEGIN","END"]:h[v]=pd.to_numeric(h[v],errors="coerce")
        h=h[h.id.isin(ids)&h.LAT.between(-90,90)&h.LON.between(-180,180)&
            (h.BEGIN<=20241231)&(h.END>=20240101)].drop_duplicates("id").copy()
        if len(h)<100:raise ValueError("insufficient history matches")
        h["stratum"]=(np.floor((h.LAT+90)/30).clip(upper=5).astype(int).astype(str)+":"+
                      np.floor((h.LON+180)/60).clip(upper=5).astype(int).astype(str))
        h["rank"]=h.id.map(rank)
        selected=h.sort_values("rank").groupby("stratum").head(4)
        return [(ids[r.id],r.stratum) for r in selected.itertuples()],"30deg_lat_x_60deg_lon_stratified_4_per_bin",None
    except Exception as e:
        # WMO prefixes are only a sampling stratum, not precise geography.
        groups={}
        for id,k in ids.items():
            if id.startswith("999999"):continue
            groups.setdefault(id[0],[]).append(k)
        return [(k,g) for g,ks in sorted(groups.items()) for k in sorted(ks,key=rank)[:12]],"fallback_station_id_prefix_stratified_12_per_bin",repr(e)
def process(job,year=YEAR,include_weather=False):
    key,stratum=job;s=session();url=BASE+"/"+key
    d=pd.read_csv(io.BytesIO(get(s,url).content),dtype=str,low_memory=False)
    req={"STATION","DATE","LATITUDE","LONGITUDE","ELEVATION","REPORT_TYPE","VIS"}
    if not req<=set(d):raise ValueError("missing required CSV fields")
    n_raw=len(d);d=d[d.REPORT_TYPE.isin(ROUTINE)].copy()
    d["time"]=pd.to_datetime(d.DATE,utc=True,errors="coerce")
    d=d.dropna(subset=["time"])
    d["slot"]=d.time.dt.round("h")
    d["offset_minutes"]=(d.time-d.slot).abs().dt.total_seconds()/60
    d=d[(d.offset_minutes<=20)&(d.slot.dt.year==year)].sort_values(["offset_minutes","time","REPORT_TYPE"]).drop_duplicates(["STATION","slot"])
    for c in ["LATITUDE","LONGITUDE","ELEVATION"]:d[c]=pd.to_numeric(d[c],errors="coerce")
    d=d[d.LATITUDE.between(-90,90)&d.LONGITUDE.between(-180,180)].copy()
    d["visibility_m"]=d.VIS.map(visibility)
    mw=[c for c in d if re.fullmatch(r"MW[1-7]",c)]
    aw=[c for c in d if re.fullmatch(r"AW[1-4]",c)]
    m=[list(filter(lambda v:v is not None,map(code,row))) for row in d[mw].itertuples(index=False,name=None)] if mw else [[] for _ in range(len(d))]
    a=[list(filter(lambda v:v is not None,map(code,row))) for row in d[aw].itertuples(index=False,name=None)] if aw else [[] for _ in range(len(d))]
    d["fog"]=[fog(v,x,y) for v,x,y in zip(d.visibility_m,m,a)]
    d["manual_weather_codes"]=[";".join(map(str,x)) for x in m]
    d["automated_weather_codes"]=[";".join(map(str,x)) for x in a]
    d["weather_code_available"]=[bool(x or y) for x,y in zip(m,a)]
    d["source_key"]=key;d["sampling_stratum"]=stratum
    # Archive all scheduled/available routine rows, including unknown labels.
    keep=["STATION","slot","time","offset_minutes","LATITUDE","LONGITUDE","ELEVATION","REPORT_TYPE",
          "visibility_m","manual_weather_codes","automated_weather_codes","weather_code_available","fog","source_key","sampling_stratum"]
    if include_weather:
        from kiri.fog_daily import decode_weather
        for name in ("TMP","DEW","WND"):
            raw=d[name] if name in d else pd.Series("",index=d.index)
            target={"TMP":"temperature_C","DEW":"dewpoint_C","WND":"wind_ms"}[name]
            d[target]=raw.map(lambda x:decode_weather(name,x))
            keep.append(target)
    o=d[keep];meta={"key":key,"stratum":stratum,"raw_rows":n_raw,"routine_hourly":len(o),
          "labelled":int(o.fog.notna().sum()),"fog":int((o.fog==1).sum()),"status":"ok"}
    return o,meta

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True);s=session()
    keys=inventory(s);selected,design,history_error=choose(s,keys)
    plan=dict(year=YEAR,inventory_count=len(keys),design=design,history_error=history_error,selected=selected)
    (out/"plan.json").write_text(json.dumps(plan,indent=2))
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        tasks={ex.submit(process,j):j for j in selected}
        for fut in concurrent.futures.as_completed(tasks):
            k,g=tasks[fut]
            try:
                d,m=fut.result();rows.append(d)
            except Exception as e:m=dict(key=k,stratum=g,status="failed",error=repr(e))
            ledger.append(m);print(json.dumps(m),flush=True)
    pd.DataFrame(ledger).sort_values("key").to_csv(out/"station_ledger.csv",index=False)
    if not rows:raise RuntimeError("no real station data")
    d=pd.concat(rows,ignore_index=True).sort_values(["STATION","slot"])
    d.to_csv(out/"visibility_hourly.csv.gz",index=False,compression="gzip")
    q=d[d.fog.notna()].copy()
    q["month"]=q.slot.dt.month
    q["local_solar_hour"]=np.floor((q.slot.dt.hour+q.LONGITUDE/15)%24).astype(int)
    q["lat_band"]=np.floor(q.LATITUDE/30)*30
    for name,fields in [("stratum",["sampling_stratum"]),("season_hour",["month","local_solar_hour"]),("latitude",["lat_band"])]:
        q.groupby(fields).fog.agg(["size","sum","mean"]).reset_index().to_csv(out/(name+".csv"),index=False)
    summary=dict(status="real_label_support_not_global_climatology",design=design,inventory_count=len(keys),
        selected=len(selected),downloaded=sum(x["status"]=="ok" for x in ledger),
        stations=int(d.STATION.nunique()),routine_hourly=len(d),labelled=len(q),fog=int((q.fog==1).sum()),
        positive_stations=int(q.loc[q.fog==1,"STATION"].nunique()),
        positive_utc_days=int(q.loc[q.fog==1,"slot"].dt.date.nunique()),
        unknown=int(d.fog.isna().sum()),negative_definition="visibility >=1km without decoded fog/ambiguity; not droplet absence",
        latitude_range=[float(d.LATITUDE.min()),float(d.LATITUDE.max())],longitude_range=[float(d.LONGITUDE.min()),float(d.LONGITUDE.max())])
    (out/"summary.json").write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if summary["downloaded"]<.8*len(selected) or summary["fog"]<100:raise RuntimeError("insufficient real label support")
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",required=True);run(a.parse_args().out)
