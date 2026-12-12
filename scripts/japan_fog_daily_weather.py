"""Reacquire actual scheduled ISD weather on fixed V0.4 station cohort."""
import argparse,concurrent.futures,json,pathlib
import numpy as np
import pandas as pd
from scripts.global_visibility import process
from scripts.japan_fog_multiyear import cohort
from kiri.fog_daily import daily

YEARS=(2021,2022,2023,2024)

def one(s,year):
    r=dict(station=s.station,year=year,status="blocked")
    try:
        d,m=process((f"{year}/{s.station}.csv","Japan"),year=year,include_weather=True)
        r.update(downloaded=True,raw_rows=m["raw_rows"])
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s.station:
            return None,dict(r,reason="station_identity")
        for k,x,tol in [("LATITUDE",s.lat,.02),("LONGITUDE",s.lon,.02),("ELEVATION",s.elevation,50)]:
            a=d[k].dropna()
            if not len(a) or np.max(abs(a-x))>tol:return None,dict(r,reason="geometry_changed")
        q=daily(d,year);q["station"]=s.station
        r.update(status="ok",reason="",eligible_days=len(q),fog_days=int(q.fog.eq(1).sum()),
                 clear_days=int(q.fog.eq(0).sum()),explicit_clear_days=int(q.explicit_negative.sum()))
        return q,r
    except Exception as e:return None,dict(r,downloaded=r.get("downloaded",False),reason="source_or_parse",error=repr(e))

def run(stations,year,out):
    if year not in YEARS:raise ValueError("wrong year")
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=cohort(stations)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        rows=list(ex.map(lambda x:one(x,year),d.itertuples(index=False)))
    ledger=pd.DataFrame([r for q,r in rows])
    q=pd.concat([q for q,r in rows if q is not None],ignore_index=True) if any(q is not None for q,r in rows) else pd.DataFrame(columns=["station","day","fog","temperature","wind","depression","explicit_negative"])
    if q.duplicated(["station","day"]).any():raise ValueError("duplicate day")
    q.to_csv(out/"station_day_weather.csv.gz",index=False)
    ledger.to_csv(out/"station_year_daily_ledger.csv",index=False)
    r=dict(year=year,planned=len(d),downloaded=int(ledger.downloaded.eq(True).sum()),
        stable=int(ledger.status.eq("ok").sum()),eligible_days=len(q),fog_days=int(q.fog.eq(1).sum()),
        clear_days=int(q.fog.eq(0).sum()),positive_stations=int(q.loc[q.fog.eq(1),"station"].nunique()),
        explicit_clear_days=int(q.explicit_negative.sum()))
    (out/"summary.json").write_text(json.dumps(r,indent=2))
    print("DAILY_WEATHER "+json.dumps(r),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--year",required=True,type=int);p.add_argument("--out",required=True);a=p.parse_args()
    run(a.stations,a.year,a.out)
