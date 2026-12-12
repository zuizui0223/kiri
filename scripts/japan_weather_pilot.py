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

def observations(day):
    p=[("network","JP_ASOS"),("data","vsby"),("data","metar"),
       ("year1",day.year),("month1",day.month),("day1",day.day)]
    nextday=day+dt.timedelta(days=1)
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

def nearest_index(gid,lon,lat):
    import eccodes as ec
    ni,nj=int(ec.codes_get(gid,"Ni")),int(ec.codes_get(gid,"Nj"))
    if ec.codes_get(gid,"gridType")!="regular_ll" or ec.codes_get(gid,"jPointsAreConsecutive") or ec.codes_get(gid,"alternativeRowScanning"):
        raise ValueError("unexpected GFS scanning grid")
    x0=ec.codes_get(gid,"longitudeOfFirstGridPointInDegrees")
    y0=ec.codes_get(gid,"latitudeOfFirstGridPointInDegrees")
    dx=ec.codes_get(gid,"iDirectionIncrementInDegrees")*(-1 if ec.codes_get(gid,"iScansNegatively") else 1)
    dy=ec.codes_get(gid,"jDirectionIncrementInDegrees")*(1 if ec.codes_get(gid,"jScansPositively") else -1)
    ix=np.rint((np.asarray(lon)-x0)/dx).astype(int)%ni
    iy=np.rint((np.asarray(lat)-y0)/dy).astype(int)
    if np.any((iy<0)|(iy>=nj)):raise ValueError("latitude out of bounds")
    return iy*ni+ix

def select_record(lines, key, average=False):
    """Choose temporal statistic explicitly, with no implicit average fallback."""
    hits=[i for i,v in enumerate(lines) if tuple(v[3:5])==key]
    if average:
        hits=[i for i in hits if re.fullmatch(r"0-6 hour ave(?: fcst)?",lines[i][5].strip())]
    else:
        hits=[i for i in hits if re.fullmatch(r"6 hour fcst",lines[i][5].strip())]
    return hits

def sample(t,lon,lat,ledger):
    """6h lead forecasts; avoids same-time station assimilation, not independent
    of earlier observations. Cloud cover/base/top may be 0-6h means."""
    import eccodes as ec
    init=t-dt.timedelta(hours=6)
    stem=f"{GFS}/gfs.{init:%Y%m%d}/{init:%H}/atmos/gfs.t{init:%H}z.pgrb2.0p25.f006"
    ledger["gfs"]=stem;ledger["init_utc"]=init.isoformat()
    lines=[v.split(":") for v in get(stem+".idx").text.splitlines() if v.strip()]
    out={};meta={};ledger["fields"]=meta
    ledger["cloud_index_candidates"]=[":".join(v) for v in lines if len(v)>5 and v[3] in {"LCDC","MCDC","HCDC","TCDC","PRES"} and "cloud" in v[4] and "mb" not in v[4]]
    for name,key in FIELDS.items():
        match=select_record(lines,key,average=name in {"low_base_p","low_top_p"})
        if len(match)!=1:
            meta[name]={"error":f"expected 1 field; got {len(match)}"}
            if name in REQUIRED:raise ValueError(f"missing or ambiguous GFS {name} {key} {match}")
            out[name]=np.full(len(lon),np.nan);continue
        i=match[0];start=int(lines[i][1]);end=int(lines[i+1][1])-1 if i+1<len(lines) else None
        if end is None:raise ValueError("selected final GRIB record unsupported")
        if end-start+1>20_000_000:raise ValueError("unexpected record size")
        r=get(stem,headers={"Range":f"bytes={start}-{end}"},stream=True)
        try:
            if r.status_code!=206 or int(r.headers.get("Content-Length",0))!=end-start+1:
                raise ValueError("GFS range not honored")
            raw=r.content
        finally:r.close()
        if len(raw)!=end-start+1:raise ValueError("short GRIB range")
        gid=ec.codes_new_from_message(raw)
        try:
            idx=nearest_index(gid,lon,lat)
            v=ec.codes_get_array(gid,"values")[idx].astype(float)
            missing=ec.codes_get(gid,"missingValue")
            v[(v==missing)|(abs(v)>1e10)]=np.nan
            out[name]=v
            meta[name]={"index":":".join(lines[i]),"units":str(ec.codes_get(gid,"units")),
                        "step_range":str(ec.codes_get(gid,"stepRange"))}
        finally:ec.codes_release(gid)
    ledger["fields"]=meta
    return pd.DataFrame(out)

def pressure_height(p_pa,pressures_pa,heights):
    """Log-pressure interpolation; never extrapolate beyond valid profile."""
    p=np.asarray(pressures_pa,float);z=np.asarray(heights,float)
    ok=np.isfinite(p)&np.isfinite(z)&(p>0)
    if not np.isfinite(p_pa) or p_pa<=0 or ok.sum()<2:return np.nan
    p,z=p[ok],z[ok];o=np.argsort(p);p,z=p[o],z[o]
    p,ix=np.unique(p,return_index=True);z=z[ix]
    if p_pa<p[0] or p_pa>p[-1] or np.any(np.diff(z)>=0):return np.nan
    return float(np.interp(np.log(p_pa),np.log(p),z))

def derive(x):
    x=x.copy()
    x["dewpoint_depression_K"]=x.t2m-x.d2m
    x["wind_speed_ms"]=np.hypot(x.u10m,x.v10m)
    x["lcl_agl_m_proxy"]=np.where(x.dewpoint_depression_K>=0,125*x.dewpoint_depression_K,np.nan)
    for key in ("base","top"):
        val=[]
        for _,r in x.iterrows():
            ps=np.array(LEVELS)*100.;zs=r[[f"z{k}" for k in LEVELS]].to_numpy(float)
            ok=ps<r.surface_p
            p=np.r_[ps[ok],r.surface_p];z=np.r_[zs[ok],r.surface_z]
            val.append(pressure_height(r[f"low_{key}_p"],p,z))
        x[f"low_{key}_msl_m"]=val
    valid=(x.low_cover>0)&(x.low_base_msl_m<=x.low_top_msl_m)
    x.loc[~valid,["low_base_msl_m","low_top_msl_m"]]=np.nan
    for name in ("low_cover","mid_cover","high_cover"):
        x.loc[~x[name].between(0,100),name]=np.nan
    x["upper_cover_proxy"]=x[["mid_cover","high_cover"]].max(axis=1,skipna=False)
    # Not a measured opacity mask. Overlap is unknown; max is a lower bound on union.
    x["upper_cover_regime"]=np.select([x.upper_cover_proxy>=80,x.upper_cover_proxy<=20],
                                     ["large_model_upper_cover","small_model_upper_cover"],"unresolved")
    return x

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    # Eight dates every four days, two slots each; fixed independent of labels.
    days=[dt.datetime(2024,6,1,tzinfo=UTC)+dt.timedelta(days=4*i) for i in range(8)]
    ledgers=[];matched=[];mount=[];obs_only=[]
    for i,day in enumerate(days):
        try:q,url=observations(day)
        except Exception as e:q=pd.DataFrame();url=repr(e)
        for hour in (0,12):
            t=day.replace(hour=hour);ledger={"time_utc":t.isoformat(),"IEM":url}
            try:
                if q.empty:raise ValueError("no valid surface observations")
                d=q.assign(dt_min=(q.valid-pd.Timestamp(t)).abs().dt.total_seconds()/60)
                d=d[d.dt_min<=30].sort_values(["dt_min","valid"]).drop_duplicates("station").copy()
                if d.empty:raise ValueError("no routine observations within 30 minutes")
                obs_only.append(d.assign(slot=t.isoformat(),day=day.date().isoformat(),split=("train","train","cal","test")[i%4]))
                ledger["observed_fog_labels"]=int((d.fog==1).sum());ledger["observed_nonfog_labels"]=int((d.fog==0).sum())
                # Additional fixed mountain points; not labelled observations.
                coords=pd.concat([d[["lon","lat"]],pd.DataFrame({"lon":[138.75,138.85,138.75,138.85],
                      "lat":[36.85,36.85,36.95,36.95]})],ignore_index=True)
                fields=derive(sample(t,coords.lon.to_numpy(),coords.lat.to_numpy(),ledger))
                d=d.reset_index(drop=True);d=pd.concat([d,fields.iloc[:len(d)].reset_index(drop=True)],axis=1)
                d["slot"]=t.isoformat();d["day"]=day.date().isoformat()
                # Splits remain fixed even if there are failed slots.
                d["split"]=("train","train","cal","test")[i%4]
                matched.append(d)
                m=pd.concat([coords.tail(4).reset_index(drop=True),fields.tail(4).reset_index(drop=True)],axis=1)
                m["slot"]=t.isoformat();mount.append(m)
                ledger.update(status="ok",station_matches=len(d),fog_labels=int((d.fog==1).sum()),
                    nonfog_labels=int((d.fog==0).sum()),mountain_valid_layers=int(m.low_base_msl_m.notna().sum()))
            except Exception as e:ledger.update(status="failed",error=repr(e))
            ledgers.append(ledger);(out/"ledger.json").write_text(json.dumps(ledgers,indent=2))
            print(json.dumps({k:v for k,v in ledger.items() if k!="fields"}),flush=True)
        time.sleep(.5)
    if obs_only:pd.concat(obs_only,ignore_index=True).to_csv(out/"observations_only.csv",index=False)
    if matched:
        x=pd.concat(matched,ignore_index=True);x.to_csv(out/"japan_station_matches.csv",index=False)
        m=pd.concat(mount,ignore_index=True);m.to_csv(out/"mountain_weather_priors.csv",index=False)
    else:raise RuntimeError("no matched real data; inspect ledger")
    eligible=x[x.fog.notna()]
    groups=eligible.groupby(["split","upper_cover_regime"]).fog.agg(["size","sum","mean"]).reset_index()
    groups.to_csv(out/"label_support_by_regime.csv",index=False)
    report=dict(status="real_data_support_audit_not_calibrated",planned_slots=len(days)*2,successful_slots=len(mount),
       stations=int(x.station.nunique()),matches=len(x),labelled=len(eligible),fog=int((eligible.fog==1).sum()),
       low_cloud_height_valid=int(m.low_base_msl_m.notna().sum()),mountain_prior_rows=len(m),
       labels_by_regime=groups.to_dict("records"),
       note="GFS 0.25 degree six-hour forecast; upper cover proxy only; airport observations not mountain validation")
    (out/"support.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if len(mount)<12 or eligible.empty:raise RuntimeError("insufficient acquisition/label coverage")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);run(p.parse_args().out)
