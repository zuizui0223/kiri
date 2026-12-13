"""V0.45 frozen PoMS preceding-week weather support; no response model."""
import argparse,concurrent.futures,hashlib,io,json,pathlib,tempfile,zipfile
import numpy as np
import pandas as pd
from kiri.poms_count_support import prepare,count_panels
from kiri.poms_temporal_support import preceding_local_slots,temporal_support
from kiri.poms_weather import parse_station_year
from scripts.global_visibility import BASE,session
from scripts.uk_monitoring_fog import bng_corner
from scripts.uk_pair_capacity_ceiling import no_dem_geometry
from scripts.uk_poms_inventory import MEMBER_SHA,URL,UID,protocol_text
from scripts.uk_standardized_survey_inventory import acquire

WEATHER_SHA="84fa79bce8257555619774fd8f4f92c280974f2ccd06b28c09940b5e979f098d"
PRIOR_SHA="db1a71e8283605e81a25181cc3bc8f0cb06dcf83e8e201088964645e27edc257"
MAX_BYTES=64_000_000

def weather_jobs(samples,roster):
    """All valid dates, irrespective of focal counts or sample eligibility."""
    sites=roster.set_index("station",drop=False).to_dict(orient="index");keys=set()
    for station,date in samples.loc[samples.date_valid&samples.date_parsed.notna(),
            ["station","date_parsed"]].drop_duplicates().itertuples(index=False,name=None):
        if station not in sites:raise ValueError("unfrozen weather station")
        keys.update((station,int(year)) for year in preceding_local_slots(date).year.unique())
    if len(keys)>49:raise ValueError("station-year acquisition cap")
    return [(sites[station],year) for station,year in sorted(keys)]

def load_release(path):
    tables={};doc=None
    with zipfile.ZipFile(path) as z:
        if sum(x.file_size for x in z.infolist())>400_000_000:raise ValueError("expanded source cap")
        for name,digest in MEMBER_SHA.items():
            matches=[n for n in z.namelist() if pathlib.PurePosixPath(n).name==name]
            if len(matches)!=1:raise ValueError("source member roster")
            raw=z.read(matches[0])
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("pinned PoMS source drift")
            if name.endswith(".csv"):
                try:d=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="utf-8-sig",low_memory=False)
                except UnicodeDecodeError:d=pd.read_csv(io.BytesIO(raw),dtype=str,encoding="cp1252",low_memory=False)
                tables[name.rsplit("_",1)[-1][:-4]]=d
            else:doc=protocol_text(raw)
    if doc is None or len(doc)!=324:raise ValueError("protocol drift")
    ack=doc.index("The following acknowledgement is required for use of this dataset:")
    return tables," ".join(doc[ack+1:ack+3])

def frozen_geometry(samples,roster,prior):
    q=samples[samples.sample_projection.eq("OSGB")&samples.year.between(2017,2023)].copy()
    coords=np.array([bng_corner(x) for x in q.x1km_square],float)
    q["east"]=coords[:,0];q["north"]=coords[:,1];q["size"]=coords[:,2]
    q=q[q["size"].eq(1000)&np.isfinite(q[["east","north"]]).all(axis=1)].copy()
    if len(q)!=6688 or len(roster)!=237 or roster.station.duplicated().any():raise ValueError("fixed source geometry")
    panels={}
    for radius in (5,10):
        g=no_dem_geometry(q,roster.assign(complete_weather=True),radius*1000,monad=True)
        old=next(p for p in prior["panels"] if p["radius_km"]==radius)
        if count_panels(g)!=old["geometry_only_panels"]:raise ValueError("V0.44 geometry/capacity replay")
        panels[radius]=g
    if panels[10].station.nunique()!=7:raise ValueError("seven-station roster changed")
    return panels

def legacy_counts(weather,historical,original):
    frames=[pd.read_csv(path,dtype={"station":str}) for path in
        (pathlib.Path(weather)/"additional_station_years.csv",
         pathlib.Path(historical)/"historical_station_year_ledger.csv",
         pathlib.Path(original)/"station_year_ledger.csv")]
    d=pd.concat(frames,ignore_index=True);d=d[d.labelled.notna()&d.positive.notna()]
    if d.duplicated(["station","year"]).any():raise ValueError("ambiguous legacy weather keys")
    return {(str(r.station),int(r.year)):(int(r.labelled),int(r.positive)) for r in d.itertuples()}

def fetch_job(job,cache,legacy):
    site,year=job;station=site["station"]
    row=dict(station=station,year=year,status="unavailable",downloaded=False)
    path=pathlib.Path(cache)/(station+"_"+str(year)+".csv")
    try:
        if path.exists():
            if path.stat().st_size>MAX_BYTES:raise ValueError("weather cache byte cap")
            raw=path.read_bytes()
        else:
            with session().get(f"{BASE}/{year}/{station}.csv",stream=True,timeout=(15,90)) as response:
                response.raise_for_status();data=bytearray()
                for chunk in response.iter_content(1024*1024):
                    data.extend(chunk)
                    if len(data)>MAX_BYTES:raise ValueError("weather byte cap")
                raw=bytes(data)
            path.write_bytes(raw)
        row.update(downloaded=True,bytes=len(raw),source_sha256=hashlib.sha256(raw).hexdigest())
        q,meta=parse_station_year(raw,site,year);row.update(meta)
        old=legacy.get((station,year))
        if old is not None:
            slots=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="6h",inclusive="left",tz="UTC")
            label=q.reindex(slots);actual=(int(label.notna().sum()),int(label.eq(1).sum()))
            row["legacy_six_hour_replayed"]=actual==old
            if actual!=old:raise ValueError("archived six-hour label counts changed")
        else:row["legacy_six_hour_replayed"]=None
        row["status"]="acquired_geometry_checked"
        return row,q
    except Exception as exc:
        row["reason"]=type(exc).__name__+": "+str(exc)[:250]
        return row,None

def run(args):
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    roster_path=pathlib.Path(args.weather)/"expanded_weather_stations.csv"
    if hashlib.sha256(roster_path.read_bytes()).hexdigest()!=WEATHER_SHA:raise ValueError("frozen weather roster drift")
    prior_path=pathlib.Path(args.prior_count)
    if hashlib.sha256(prior_path.read_bytes()).hexdigest()!=PRIOR_SHA:raise ValueError("V0.44 aggregate evidence drift")
    prior=json.loads(prior_path.read_text())
    if prior["status"]!="documented_count_and_capacity_audit_no_effect_fit":raise ValueError("V0.44 status")
    with tempfile.TemporaryDirectory() as temporary:
        source=pathlib.Path(args.poms_zip) if args.poms_zip else pathlib.Path(temporary)/"poms.zip"
        if args.poms_zip:
            if source.stat().st_size>100_000_000:raise ValueError("PoMS source byte cap")
            archive=dict(url=URL,bytes=source.stat().st_size,sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        else:archive=acquire(session(),URL,source,100_000_000)
        tables,attribution=load_release(source)
        samples,counts=prepare(tables["samples"],tables["insects"],tables["flowers"])
        if counts!=prior["counts"]:raise ValueError("V0.44 exact count replay")
        roster=pd.read_csv(roster_path,dtype={"station":str});mapped=frozen_geometry(samples,roster,prior)
        jobs=weather_jobs(mapped[10],roster)
        plan=dict(status="frozen_before_hourly_acquisition",source_run=49179818624,
            weather_roster_sha256=WEATHER_SHA,count_evidence_sha256=PRIOR_SHA,
            stations=7,station_years=len(jobs),window="seven_complete_preceding_Europe_London_civil_days",
            minimum_known_fraction=.8,minimum_each_local_day=.75,
            requests=[dict(station=site["station"],year=year) for site,year in jobs])
        (out/"weather_plan.json").write_text(json.dumps(plan,indent=2,allow_nan=False)+"\n")
        print("POMS_TEMPORAL_PLAN "+json.dumps({k:v for k,v in plan.items() if k!="requests"}),flush=True)
        if args.plan_only:return
        cache=pathlib.Path(args.weather_cache) if args.weather_cache else pathlib.Path(temporary)/"weather"
        cache.mkdir(parents=True,exist_ok=True);legacy=legacy_counts(args.weather,args.historical,args.original);got=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for item in executor.map(lambda job:fetch_job(job,cache,legacy),jobs):
                got.append(item)
                if len(got)%5==0 or len(got)==len(jobs):
                    print("POMS_WEATHER_PROGRESS "+json.dumps(dict(completed=len(got),planned=len(jobs),
                        acquired=sum(q is not None for r,q in got))),flush=True)
        ledger=pd.DataFrame([r for r,q in got]);ledger.to_csv(out/"weather_ledger.csv",index=False)
        hourly={(r["station"],int(r["year"])):q for r,q in got if q is not None}
        panels=[temporal_support(mapped[radius],hourly,radius) for radius in (5,10)]
        report=dict(status="temporal_exposure_support_only_no_effect_fit" if hourly else "blocked_weather_acquisition",
            doi="10.5285/"+UID,attribution=attribution,archive=archive,member_sha256=MEMBER_SHA,
            source_count_run=49179818624,plan={k:v for k,v in plan.items() if k!="requests"},
            acquisition=dict(requested=len(jobs),downloaded=sum(bool(r["downloaded"]) for r,q in got),
                acquired=len(hourly),geometry_checked_stations=len({s for s,y in hourly}),
                legacy_six_hour_replays=sum(r.get("legacy_six_hour_replayed") is True for r,q in got),
                failures={str(k):int(v) for k,v in ledger.loc[ledger.status.eq("unavailable"),"reason"].value_counts().items()} if "reason" in ledger else {}),
            panels=panels,
            warning="New post-capacity preceding-week diagnostic, not a validated biological lag or effect. Fixed optimistic geometry lacks terrain and historical nearest-network validation. Known-label hourly station fog is not trap microclimate. Dates/traps are correlated within seven sites; original six-pair spatial gate remains failed. Exact recorded-label catches only, no occupancy or species identification completeness. No effect fit, p-value, new taxon, lag search or raw survey data exported.")
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
        print("POMS_TEMPORAL_ACQUISITION "+json.dumps(report["acquisition"],allow_nan=False),flush=True)
        for panel in panels:
            for row in panel["panels"]:
                print("POMS_TEMPORAL_SUPPORT "+json.dumps(dict(radius_km=panel["radius_km"],species=row["species"],
                    scope=row["scope"],visits=row["monad_date_visits"],supported_visits=row["supported"]["monad_date_visits"],
                    supported_positive_visits=row["supported"]["positive_monad_date_visits"],
                    supported_positive_stations=row["supported"]["positive_stations"],
                    supported_fog_visits=row["supported_fog_visits"],joint_visits=row["supported_positive_capture_and_fog_visits"],
                    varying_stations=row["within_station_variation"]["stations_with_varying_fog_rate"]),allow_nan=False),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("weather","historical","original","out"):parser.add_argument("--"+key,required=True)
    parser.add_argument("--prior-count",default="results/evidence/poms_count_support_v044.json")
    parser.add_argument("--poms-zip");parser.add_argument("--weather-cache")
    parser.add_argument("--plan-only",action="store_true");run(parser.parse_args())
