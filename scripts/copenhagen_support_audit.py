"""Replay V0.41 acquisition and diagnose the failure of exposure support."""
import argparse,concurrent.futures,hashlib,json,pathlib
import numpy as np
import pandas as pd
import requests
from kiri.copenhagen_fog_support import FOCUS,dwca_tables,event_intervals
from kiri.copenhagen_support_audit import audit
from scripts.copenhagen_fog_support import ARCHIVE,DOI,fetch_weather

def run(prior,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    prior=pathlib.Path(prior)
    old=json.loads((prior/"summary.json").read_text())
    if old["archive"]["events"]!=576 or old["archive"]["occurrence_rows"]!=44088 or old["events"]["valid_intervals"]!=432:
        raise ValueError("V0.41 archive denominators")
    sites=json.loads((prior/"historical_station_plan.json").read_text())
    ledger=pd.read_csv(prior/"weather_ledger.csv",dtype={"station":str})
    if sites!=old["station_plan"] or len(ledger)!=47 or ledger.duplicated(["station","year"]).any():
        raise ValueError("V0.41 station roster")
    with requests.get(ARCHIVE,stream=True,timeout=(20,90)) as r:
        r.raise_for_status();b=bytearray()
        for chunk in r.iter_content(1024*1024):
            b.extend(chunk)
            if len(b)>20*1024**2:raise ValueError("archive cap")
    sha=hashlib.sha256(b).hexdigest()
    if sha!=old["archive"]["sha256"]:
        raise ValueError("archive bytes changed; no silent source replacement")
    t=dwca_tables(bytes(b));ev=t["Event"];oc=t["Occurrence"]
    e=event_intervals(ev)
    if len(ev)!=576 or len(oc)!=44088 or e.valid_interval.sum()!=432:
        raise ValueError("event roster replay")
    # Actual archive fields, not assumed operational duration. Never export
    # arbitrary remarks text or personal information.
    effort={}
    for k in ("samplingProtocol","sampleSizeValue","sampleSizeUnit","samplingEffort","eventRemarks"):
        v=ev[k].astype(str).str.strip()
        effort[k]=dict(nonblank=int(v.ne("").sum()),unique_nonblank=int(v[v.ne("")].nunique()))
        if k=="sampleSizeUnit":
            effort[k]["counts"]={str(i):int(n) for i,n in v.value_counts().items()}
    z=e[e.valid_interval].copy()
    numeric=pd.to_numeric(ev.sampleSizeValue,errors="coerce")
    effort["numeric_sample_size"]=int(np.isfinite(numeric).sum())
    effort["event_span_days_median"]=float(z.span_days.median())
    effort["start_month_counts"]={str(k):int(v) for k,v in z.start.dt.month.value_counts().sort_index().items()}
    # Exact names plus an epithet inventory (not synonym assignment).
    names=oc.scientificName.str.strip().str.split().str[:2].str.join(" ")
    count=pd.to_numeric(oc.individualCount,errors="coerce")
    focal=[]
    for sp in FOCUS:
        q=names.eq(sp);ids=set(oc.loc[q&np.isfinite(count)&count.ge(0),"_coreid"])
        v=oc.loc[names.str.split().str[-1].eq(sp.split()[-1]),"scientificName"]
        focal.append(dict(species=sp,exact_rows=int(q.sum()),valid_events=len(ids&set(z._id)),
             same_epithet_names=sorted(set(v.astype(str)))[:30]))
    print("COPENHAGEN_EFFORT "+json.dumps(dict(effort=effort,focal=focal),allow_nan=False),flush=True)
    jobs=[(s,int(y)) for s in sites for y in s["years"] if ((ledger.station==s["station"])&(ledger.year==y)&ledger.status.eq("supported")).any()]
    if len(jobs)!=32:raise ValueError("frozen successful acquisition keys")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        got=list(ex.map(fetch_weather,jobs))
    q=pd.DataFrame([r for r,_ in got])
    q.to_csv(out/"weather_replay_ledger.csv",index=False)
    if any(v is None for _,v in got):raise ValueError("successful V0.41 weather source now unavailable")
    chk=q.merge(ledger,on=["station","year"],suffixes=("","_prior"),validate="one_to_one")
    if len(chk)!=32 or not chk.known.eq(chk.known_prior).all() or not chk.positive.eq(chk.positive_prior).all():
        raise ValueError("V0.41 label count drift")
    panels=[];month=[];part=[]
    for s in sites:
        w={r["year"]:v for r,v in got if r["station"]==s["station"]}
        d,m,p=audit(e,w,s)
        previous=next(x for x in old["station_support"] if x["station"]==s["station"])
        a=d[d["mode"].eq("interior")]
        if len(a)!=previous["event_weather_rows"] or int(a.supported.sum())!=previous["supported_events"] or int((a.supported&a.positive.gt(0)).sum())!=previous["positive_fog_events"]:
            raise ValueError("original station support replay")
        month.append(m.assign(station=s["station"]))
        part.append(p.assign(station=s["station"]))
        for mode,g in d.groupby("mode",sort=False):
            pos=g.positive.gt(0)
            r=dict(station=s["station"],distance_km=s["distance_km"],scope=s["scope"],mode=mode,
                events=len(g),supported=int(g.supported.sum()),
                any_observed_fog=int(pos.sum()),supported_fog=int((pos&g.supported).sum()),
                unsupported_fog=int((pos&~g.supported).sum()),
                known_event_hours=int(g.known.sum()),positive_event_hours=int(g.positive.sum()),
                failures={str(k):int(v) for k,v in g.failure.value_counts().items()},
                positive_failures={str(k):int(v) for k,v in g.loc[pos,"failure"].value_counts().items()},
                focal=[])
            for sp in FOCUS:
                ids=set(oc.loc[names.eq(sp)&np.isfinite(count)&count.ge(0),"_coreid"])
                a=g[g.event_key.isin(ids)]
                r["focal"].append(dict(species=sp,explicit_events=len(a),supported=int(a.supported.sum()),
                    any_observed_fog=int(a.positive.gt(0).sum()),supported_fog=int((a.supported&a.positive.gt(0)).sum())))
            panels.append(r);print("COPENHAGEN_AUDIT "+json.dumps(r,allow_nan=False),flush=True)
        v=p.groupby("window")[["planned","known","positive","overlap_hours"]].sum().reset_index()
        print("COPENHAGEN_PARTITION "+json.dumps(dict(station=s["station"],windows=v.to_dict("records")),allow_nan=False),flush=True)
    pd.concat(month,ignore_index=True).to_csv(out/"monthly_public_weather.csv",index=False)
    pd.concat(part,ignore_index=True).to_csv(out/"public_weather_partition.csv",index=False)
    report=dict(status="exposure_support_diagnostic_no_effect_fit",source_run=49089911390,
        doi=DOI,archive_sha256=sha,replayed_station_years=len(chk),effort=effort,focal=focal,panels=panels,
        warning="Exact V0.41 archive and successful weather key replay. Interior mapping unchanged; boundary-inclusive windows are hypothetical collection-date sensitivity only, not verified operating nights or new eligibility. All event-positive counts before coverage filtering are diagnostic, not fog exposure estimates. No inferred zero counts, no substituted fog proxy, no effect fitting, no raw biological event IDs or rows exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("COPENHAGEN_AUDIT_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="panels"},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.prior,a.out)
