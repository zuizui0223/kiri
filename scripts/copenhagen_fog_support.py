"""V0.41 independent Copenhagen sampling-event and weather readiness."""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
import requests
from kiri.copenhagen_fog_support import FOCUS,YEARS,dwca_tables,event_intervals,select_history,fog_support
from scripts.global_visibility import session,get,HISTORY,process

ARCHIVE="https://danbif.au.dk/ipt/archive.do?r=rooftop"
DOI="10.15468/xabmiz"

def fetch_weather(job):
    s,y=job;row=dict(station=s["station"],year=y,status="blocked")
    try:
        d,m=process((f"{y}/{s['station']}.csv","copenhagen_historic"),year=y)
        if d.STATION.nunique()!=1 or str(d.STATION.iloc[0])!=s["station"]:raise ValueError("station identity")
        for c,k,tol in (("LATITUDE","lat",.02),("LONGITUDE","lon",.02),("ELEVATION","elevation",50)):
            v=d[c].dropna()
            if not len(v) or np.max(abs(v-s[k]))>tol:raise ValueError("historical geometry")
        q=d.set_index("slot").fog.astype(float)
        if q.index.has_duplicates:raise ValueError("duplicate slots")
        row.update(status="supported",known=int(q.notna().sum()),positive=int(q.eq(1).sum()))
        return row,q
    except Exception as e:return dict(row,reason=repr(e)[:350]),None

def run(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    report=dict(status="support_audit_only",doi=DOI,archive_url=ARCHIVE,
        attribution="Karsholt O et al. (2016), Natural History Museum of Denmark, Insects from light trap (1992–2009), doi:10.15468/xabmiz, CC BY 4.0.",
        warning="Single rooftop light trap, not spatial distribution validation. Event interval and count support only. Interior local-night calendar is a provisional weather mapping, not verified operating nights. Missing species rows are NOT zero. Nearby historic station fog is a proxy, not trap microclimate. No response model or adaptation inference.")
    e=None
    try:
        with requests.get(ARCHIVE,stream=True,timeout=(20,90)) as r:
            r.raise_for_status();b=bytearray()
            for chunk in r.iter_content(1024*1024):
                b.extend(chunk)
                if len(b)>20*1024**2:raise ValueError("archive size cap")
        t=dwca_tables(bytes(b));ev=t["Event"];oc=t["Occurrence"]
        report["archive"]=dict(status="acquired",bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),
            events=len(ev),occurrence_rows=len(oc),event_fields=ev.columns.tolist(),occurrence_fields=oc.columns.tolist())
        e=event_intervals(ev)
        report["events"]=dict(valid_intervals=int(e.valid_interval.sum()),interval_examples=sorted(e.eventDate.unique().tolist())[:5],
            durations={str(k):int(v) for k,v in e.span_days.value_counts(dropna=False).items()})
        if "_coreid" not in oc or not set(oc._coreid)<=set(ev._id):raise ValueError("orphan occurrences")
        if "scientificName" not in oc or "individualCount" not in oc:raise ValueError("explicit count fields absent")
        name=oc.scientificName.str.strip().str.split().str[:2].str.join(" ")
        count=pd.to_numeric(oc.individualCount,errors="coerce")
        valid_ids=set(e.loc[e.valid_interval,"_id"])
        report["focal"]=[]
        for sp in FOCUS:
            m=name.eq(sp)
            a=oc[m].assign(value=count[m]);valid=a._coreid.isin(valid_ids)&np.isfinite(a.value)&a.value.ge(0)
            report["focal"].append(dict(species=sp,explicit_rows=len(a),valid_interval_rows=int(valid.sum()),
                explicit_zero_rows=int(a.value.eq(0).sum()),positive_rows=int(a.value.gt(0).sum()),
                valid_interval_events=int(a.loc[valid,"_coreid"].nunique()),
                duplicate_event_rows=int(a.duplicated("_coreid",keep=False).sum())))
        print("COPENHAGEN_ARCHIVE "+json.dumps({k:report[k] for k in ("archive","events","focal")},allow_nan=False),flush=True)
    except Exception as ex:
        report["archive_error"]=repr(ex)[:600]
        e=None
    try:
        h=pd.read_csv(io.StringIO(get(session(),HISTORY).text),dtype=str)
        sites=select_history(h)
        (out/"historical_station_plan.json").write_text(json.dumps(sites,indent=2,allow_nan=False))
        report["station_plan"]=sites
        jobs=[(s,y) for s in sites for y in s["years"]]
        if len(jobs)>240:raise ValueError("station-year cap")
        print("COPENHAGEN_PLAN "+json.dumps(dict(stations=len(sites),station_years=len(jobs)),allow_nan=False),flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            got=list(ex.map(fetch_weather,jobs))
        ledger=pd.DataFrame([r for r,_ in got]);ledger.to_csv(out/"weather_ledger.csv",index=False)
        report["weather"]=dict(planned=len(jobs),acquired=sum(v is not None for r,v in got))
        result=[]
        for s in sites:
            w={r["year"]:v for r,v in got if r["station"]==s["station"] and v is not None}
            a=dict(station=s["station"],scope=s["scope"],distance_km=s["distance_km"],years_acquired=len(w),
                known=sum(int(v.notna().sum()) for v in w.values()),fog=sum(int(v.eq(1).sum()) for v in w.values()))
            if e is not None and len(e):
                d=fog_support(e,w,s)
                q=d[d.supported]
                a.update(event_weather_rows=len(d),supported_events=len(q),positive_fog_events=int(q.positive.gt(0).sum()),
                    supported_years=int(q.year.nunique()))
            result.append(a);print("COPENHAGEN_SUPPORT "+json.dumps(a,allow_nan=False),flush=True)
        report["station_support"]=result
    except Exception as ex:report["weather_error"]=repr(ex)[:600]
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("COPENHAGEN_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
