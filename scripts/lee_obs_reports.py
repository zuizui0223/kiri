"""NOAA ISD hourly observations with Kiri V0.73 report labels and V0.74 weather QC."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.terrain_thermo_reference import temp
from kiri.antecedent_thermo import wind_speed

FALLBACK = "https://www.ncei.noaa.gov/data/global-hourly/access"
FIELDS = ["station","slot","time","REPORT_TYPE","LATITUDE","LONGITUDE","ELEVATION","visibility_m",
          "manual_weather_codes","automated_weather_codes","weather_code_available","fog",
          "t_K","td_K","depression_K","wind_ms","wind_deg","unknown_reason"]
WEATHER = ["t_K","td_K","wind_ms","wind_deg"]


def wind_direction(raw):
    """ISD positions 61-65. Source bearing in degrees clockwise from true north."""
    a = str(raw).split(",")
    if len(a)!=5 or a[1] not in gv.QC or a[2] in ("C","V") or not wind_speed(raw)>0:
        return np.nan
    if re.fullmatch(r"[0-9]{3}",a[0]) and 1<=int(a[0])<=360:
        return float(int(a[0])%360)
    return np.nan


def fetch(sid,year):
    errors=[]
    with gv.session() as session:
        for base in [gv.BASE,FALLBACK]:
            url=f"{base}/{year}/{sid}.csv"
            try:
                blob=gv.get(session,url).content
                if b'STATION' not in blob[:512]:
                    raise ValueError('not an ISD CSV')
                return blob,url
            except Exception as e:
                errors.append(str(e)[:240])
    raise RuntimeError(" / ".join(errors))


def slots(year):
    return pd.date_range(f'{year}-01-01',f'{year+1}-01-01',inclusive='left',freq='h',tz='UTC',name='slot')


def decode(data,site,year):
    sid=site['station']
    keys=['time','REPORT_TYPE']
    need={'STATION','DATE','REPORT_TYPE','LATITUDE','LONGITUDE','ELEVATION','VIS'}
    if not need.issubset(data.columns):
        raise ValueError(f"missing {sorted(need-set(data.columns))}")
    d=data[data.STATION.eq(sid)&data.REPORT_TYPE.isin(gv.ROUTINE)].copy()
    d["time"]=pd.to_datetime(d.DATE,utc=True,errors='coerce')
    d['slot']=d.time.dt.round('h')
    d['offset']=(d.time-d.slot).abs().dt.total_seconds()/60
    d=d[d.offset.le(20)&d.slot.dt.year.eq(year)].copy()
    # Match Kiri's choice of the nearest routine report before geometry filtering.
    d=d.sort_values(['offset','time','REPORT_TYPE'])
    chosen=~d.duplicated('slot')
    for c in ['LATITUDE','LONGITUDE','ELEVATION']:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    geom=(d.LATITUDE.between(-90,90)&d.LONGITUDE.between(-180,180)&
          (d.LATITUDE-float(site['lat'])).abs().le(.03)&
          ((d.LONGITUDE-float(site['lon'])+180)%360-180).abs().le(.03)&
          (d.ELEVATION-float(site['elevation_m'])).abs().le(100))
    q=d[geom&chosen].copy()
    w=d[geom].copy()
    for k,c,fn in [('t_K','TMP',temp),('td_K','DEW',temp),('wind_ms','WND',wind_speed),
                   ('wind_deg','WND',wind_direction)]:
        w[k]=w[c].map(fn).astype(float) if c in w else np.nan
    conflicts=w.groupby(keys)[WEATHER].transform("nunique").gt(1).any(axis=1)
    w=w[~conflicts].groupby(keys,as_index=False)[WEATHER].first()
    q=q.merge(w,on=keys,how='left',validate='one_to_one')
    q.loc[q.td_K>q.t_K+.5,['t_K','td_K']]=np.nan
    q['depression_K']=q.t_K-q.td_K
    q["visibility_m"]=q.VIS.map(gv.visibility).astype(float)
    def codes(pattern):
        names=[c for c in q if re.fullmatch(pattern,c)]
        if not names:return [[] for _ in range(len(q))]
        return [[v for v in map(gv.code,row) if v is not None]
                for row in q[names].itertuples(index=False,name=None)]
    mw,aw=codes(r'MW[1-7]'),codes(r'AW[1-4]')
    q['fog']=[gv.fog(v,m,a) for v,m,a in zip(q.visibility_m,mw,aw)]
    q['weather_code_available']=[int(bool(m or a)) for m,a in zip(mw,aw)]
    for k,v in [('manual_weather_codes',mw),('automated_weather_codes',aw)]:
        q[k]=[';'.join(map(str,c)) for c in v]
    q['unknown_reason']=np.where(q.fog.notna(),'',
                               np.where(q.visibility_m.isna(),'visibility_missing','ambiguous'))
    result=q.set_index("slot").reindex(slots(year))
    result['unknown_reason']=result.unknown_reason.fillna("no_report")
    result.loc[d.loc[chosen&~geom,'slot'],'unknown_reason']="geometry"
    result['station']=sid
    return result.reset_index()[FIELDS],dict(routine=len(q),geometry_rejected=int((chosen&~geom).sum()),
                                             conflicting_weather_rows=int(conflicts.sum()))


def run(src,out,year,shard,nshards):
    sites=pd.read_csv(src,dtype={'station':str}).to_dict('records')
    assert 0<=shard<nshards and len(set(s['station'] for s in sites))==len(sites)
    out.mkdir(exist_ok=True,parents=True)
    for site in sites[shard::nshards]:
        sid=site['station']
        if not re.fullmatch(r'[0-9]{11}',sid):raise ValueError(sid)
        stem=out/f'{sid}_{year}'
        info=dict(station=sid,year=year)
        try:
            blob,url=fetch(sid,year)
            info.update(url=url,sha256=hashlib.sha256(blob).hexdigest())
            a=pd.read_csv(io.BytesIO(blob),dtype=str,low_memory=False)
            df,counts=decode(a,site,year)
            info.update(status='ok',**counts)
        except Exception as e:
            info.update(status='failed',error=repr(e)[:700])
            df=pd.DataFrame({'slot':slots(year),'station':sid,'unknown_reason':'fetch_or_decode_failed'}).reindex(columns=FIELDS)
        info.update(slots=len(df),known=int(df.fog.count()),positive=int(df.fog.eq(1).sum()),
                    wind=int(df.wind_deg.count()),usable=int(df[['fog']+WEATHER].notna().all(axis=1).sum()))
        df.to_csv(str(stem)+'.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        stem.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
        print(json.dumps(info),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('src',type=Path)
    ap.add_argument('out',type=Path)
    ap.add_argument('--year',type=int,required=True)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--nshards',type=int,default=1)
    run(**vars(ap.parse_args()))
