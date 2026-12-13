"""V0.9 weather-first recording availability on exact V0.8 cohort."""
import argparse,json,pathlib,tempfile,time
import pandas as pd
from kiri.fog_daily import match_days
from kiri.fog_record_availability import evaluate
from scripts.japan_daily_fog_composition import fetch
from scripts.japan_inverse_snapshot import connect,relation,plan,SNAPSHOT
from scripts.japan_station_community import load_stations,local_dem
from scripts.japan_candidate_transfer import ORIGINAL
from scripts.japan_inverse_environment import acquire_dem
from scripts.inverse_sdm_real_pilot import climate,session

def run(station_csv,plan_json,weatherroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    m=json.loads(pathlib.Path(plan_json).read_text());urls=plan()
    if m["snapshot"]!=SNAPSHOT or m["partitions"]!=urls:raise ValueError("wrong snapshot")
    paths=sorted(pathlib.Path(weatherroot).rglob("station_day_weather.csv.gz"))
    if len(paths)!=4:raise ValueError("need exact four V0.8 daily weather artifacts")
    w=pd.concat([pd.read_csv(p,dtype={"station":str,"day":str}) for p in paths],ignore_index=True)
    if w.duplicated(["station","day"]).any() or set(w.day.str[:4])!={"2021","2022","2023","2024"}:
        raise ValueError("weather keys")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session();climate(s,p);acquire_dem(s,p)
        sites=load_stations(station_csv,p);dem=local_dem(sites,p)
    usable=sites[sites.usable].copy()
    w=w[w.station.isin(usable.station)].copy()
    if len(w)!=72438 or int(w.fog.eq(1).sum())!=161 or w.station.nunique()!=55:
        raise ValueError("V0.8 weather denominator mismatch")
    # Pair dates BEFORE opening the biodiversity records. Never condition on
    # the outcome (record availability) to choose the matched dates.
    pair_plan={"temperature_wind":match_days(w,False),
               "temperature_wind_moisture":match_days(w,True)}
    for name,p in pair_plan.items():
        print("WEATHER_PAIR_PLAN "+json.dumps(dict(scheme=name,pairs=len(p),
            sites=int(p.station.nunique()),mean_temperature_gap=float(p.temperature_gap.mean()) if len(p) else None,
            mean_wind_gap=float(p.wind_gap.mean()) if len(p) else None),allow_nan=False),flush=True)
    c=connect();rel,_=relation(c,urls)
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel);c.close()
    if len(g)!=7895 or int(g.obs5.sum())!=3829 or int(g.obs10.sum())!=8099:
        raise ValueError("V0.8 biological snapshot denominator mismatch")
    print("AVAILABILITY_JOIN "+json.dumps(dict(rows=len(g),species=int(g.sp.nunique()),
        datasets=int(g.dataset.nunique()),elapsed_s=round(time.monotonic()-start,1))),flush=True)
    tasks=[("insects_5km","insects","obs5",None),
        ("plants_5km","plants","obs5",None),
        ("amphibians_5km","amphibians","obs5",None),
        ("insects_10km","insects","obs10",None),
        ("hemiptera_5km","insects","obs5","Hemiptera")]
    rows=[]
    for label,grp,weight,order in tasks:
        q=g[g.grp.eq(grp)&g[weight].gt(0)]
        if order:q=q[q.taxorder.eq(order)]
        for ds in sorted(set(q.dataset)|{ORIGINAL}):
            a=q[q.dataset.eq(ds)].groupby(["station","day","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})
            r=evaluate(w,a,usable,pair_plan)
            rec=dict(analysis=label,dataset=str(ds),records=int(a.n.sum()),species=int(a.sp.nunique()),**r)
            rows.append(rec)
            print("AVAILABILITY_PANEL "+json.dumps(rec,allow_nan=False),flush=True)
    report=dict(status="weather_first_database_record_availability_not_ecological_absence",
        source_run=49012851672,snapshot=SNAPSHOT,weather_sites=int(w.station.nunique()),weather_days=len(w),
        fog_days=int(w.fog.eq(1).sum()),panels=rows,
        warning="Zero is no qualifying record in this snapshot/catchment, not no survey or no organism. Calendar uniform-date null is descriptive; not a calibrated p-value. Weather-first pairs are nonrandom, residual rain, humidity, observer and seasonal confounding remain. Same historical biology as V0.8; not independent validation.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    primary=[x for x in rows if x["dataset"]==ORIGINAL]
    print("AVAILABILITY_SUMMARY "+json.dumps(dict(status=report["status"],primary=primary),allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","plan","weather","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.plan,a.weather,a.out)
