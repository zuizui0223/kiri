"""Same-station same-month fog/clear-day matched record composition."""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_daily import evaluate
from scripts.japan_inverse_snapshot import connect,relation,plan,SNAPSHOT
from scripts.japan_station_community import load_stations,local_dem
from scripts.japan_candidate_transfer import frozen,ORIGINAL
from scripts.japan_inverse_environment import acquire_dem
from scripts.inverse_sdm_real_pilot import climate,session

def fetch(c,rel):
    # Rank nearest observed station before filtering usability. Require the
    # coordinate error circle to fit the catchment and unambiguous station
    # assignment; don't use a farther station when nearest is unsupported.
    sql=f"""
    WITH records AS (
      SELECT CAST(gbifid AS VARCHAR) id,CAST(datasetkey AS VARCHAR) dataset,
      CAST(specieskey AS VARCHAR) sp,CAST(species AS VARCHAR) species,
      CASE WHEN upper(kingdom)='PLANTAE' THEN 'plants'
           WHEN upper(kingdom)='FUNGI' THEN 'fungi'
           WHEN upper("class")='INSECTA' THEN 'insects'
           WHEN upper("class")='AMPHIBIA' THEN 'amphibians' END grp,
      coalesce(nullif(trim(CAST("order" AS VARCHAR)),''),'unknown') taxorder,
      decimallatitude lat,decimallongitude lon,coordinateuncertaintyinmeters u,
      nullif(trim(CAST(recordedby AS VARCHAR)),'') observer,
      try_cast(year AS INTEGER) yy,try_cast(month AS INTEGER) mm,try_cast(day AS INTEGER) dd
      FROM {rel}
      WHERE countrycode='JP' AND upper(occurrencestatus)='PRESENT'
        AND upper(basisofrecord)='HUMAN_OBSERVATION'
        AND try_cast(year AS INTEGER) BETWEEN 2021 AND 2024
        AND decimallatitude>=24 AND decimallatitude<46
        AND decimallongitude>=125 AND decimallongitude<146
        AND coordinateuncertaintyinmeters>0 AND coordinateuncertaintyinmeters<=500
        AND gbifid IS NOT NULL AND specieskey IS NOT NULL AND species IS NOT NULL AND datasetkey IS NOT NULL
        AND (upper(kingdom) IN ('PLANTAE','FUNGI') OR upper("class") IN ('INSECTA','AMPHIBIA'))
        AND NOT regexp_matches(upper(coalesce(CAST(issue AS VARCHAR),'')),
          'COORDINATE_INVALID|COORDINATE_OUT_OF_RANGE|ZERO_COORDINATE|COUNTRY_COORDINATE_MISMATCH|COORDINATE_REPROJECTION_FAILED')
        AND NOT regexp_matches(upper(coalesce(CAST(establishmentmeans AS VARCHAR),'')),'CULTIVATED|CAPTIVE|MANAGED')
    ), unique_records AS (
      SELECT DISTINCT * FROM records
    ), distance AS (
      SELECT r.*,s.station,s.elevation,s.usable,
      2*6371000*asin(sqrt(least(1.0,pow(sin(radians(r.lat-s.lat)/2),2)
           +cos(radians(r.lat))*cos(radians(s.lat))*pow(sin(radians(r.lon-s.lon)/2),2)))) dist
      FROM unique_records r JOIN station_table s
      ON abs(r.lat-s.lat)<=.15 AND abs(r.lon-s.lon)<=.25
    ), ranked AS (
      SELECT *,row_number() OVER(PARTITION BY id ORDER BY dist,station) rk,
        lead(dist) OVER(PARTITION BY id ORDER BY dist,station) d2
      FROM distance WHERE dist<=11000
    ), matched AS (
      SELECT r.*,d.dem
      FROM ranked r JOIN dem_table d
        ON d.ix=CAST(floor(r.lon*12) AS INTEGER) AND d.iy=CAST(floor(r.lat*12) AS INTEGER)
      WHERE rk=1 AND dist+u<=10000 AND (d2 IS NULL OR d2-dist>2*u)
        AND usable AND abs(d.dem-r.elevation)<=100
    )
    SELECT dataset,grp,taxorder,sp,species,station, strftime(try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE),'%Y-%m-%d') AS day,
      count(DISTINCT id) FILTER(WHERE dist+u<=5000) raw5,
      count(DISTINCT id) raw10,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000 AND observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs5,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs10
    FROM matched WHERE grp IS NOT NULL AND observer IS NOT NULL AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL GROUP BY ALL
    """
    return c.execute(sql).fetchdf()


def run(station_csv,plan_json,candidate_csv,weatherroot,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    m=json.loads(pathlib.Path(plan_json).read_text());urls=plan()
    if m["snapshot"]!=SNAPSHOT or m["partitions"]!=urls:raise ValueError("wrong snapshot")
    cands=frozen(candidate_csv)
    paths=sorted(pathlib.Path(weatherroot).rglob("station_day_weather.csv.gz"))
    if len(paths)!=4:raise ValueError("need four daily weather artifacts")
    w=pd.concat([pd.read_csv(p,dtype={"station":str,"day":str}) for p in paths],ignore_index=True)
    if w.duplicated(["station","day"]).any() or not set(w.day.str[:4]).issubset({"2021","2022","2023","2024"}):
        raise ValueError("weather keys")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session();climate(s,p);acquire_dem(s,p)
        sites=load_stations(station_csv,p);dem=local_dem(sites,p)
    usable=sites[sites.usable].copy()
    w=w[w.station.isin(usable.station)].copy()
    c=connect();rel,_=relation(c,urls)
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel);c.close()
    print("DAILY_JOIN "+json.dumps(dict(rows=len(g),species=int(g.sp.nunique()),datasets=int(g.dataset.nunique()),
        obs5=int(g.obs5.sum()),obs10=int(g.obs10.sum()),elapsed_s=round(time.monotonic()-start,1))),flush=True)
    results=[];species=[]
    tasks=[
        ("insect_5km_primary","insects","obs5",None,None),
        ("plant_5km_comparator","plants","obs5",None,None),
        ("amphibian_5km_comparator","amphibians","obs5",None,None),
        ("insect_10km_sensitivity","insects","obs10",None,"observer_day_10km"),
        ("hemiptera_5km_sensitivity","insects","obs5","Hemiptera","observer_day_order_5km")]
    for label,grp,weight,order,family in tasks:
        q=g[g.grp.eq(grp)&g[weight].gt(0)]
        if order:q=q[q.taxorder.eq(order)]
        # Source-specific recording composition. Include original panel even
        # if absent; other datasets remain separate, no pooled protocols.
        datasets=sorted(set(q.dataset)|{ORIGINAL})
        for ds in datasets:
            a=q[q.dataset.eq(ds)].groupby(["station","day","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})
            f=cands[cands.analysis.eq(family)] if family and ds==ORIGINAL else None
            for moisture in (False,True):
                r,sp=evaluate(a,w,usable,f,moisture)
                rec=dict(analysis=label,dataset=str(ds),count=int(a.n.sum()),species=int(a.sp.nunique()),**r)
                results.append(rec);print("DAILY_PANEL "+json.dumps(rec,allow_nan=False),flush=True)
                if f is not None and not sp:
                    sp=[dict(sp=str(x.sp),species_name=x.species_name,original_direction=int(x.original_direction),
                        status="blocked",reason=r["reason"]) for x in f.itertuples(index=False)]
                species.extend(dict(analysis=label,dataset=str(ds),moisture_matched=moisture,**x) for x in sp)
    r=pd.DataFrame(results);sp=pd.DataFrame(species)
    r.to_csv(out/"daily_community_panels.csv",index=False)
    sp.to_csv(out/"daily_candidate_contrasts.csv",index=False)
    primary=r[(r.dataset==ORIGINAL)&~r.moisture_matched]
    rep=dict(status="within_station_day_record_composition_not_activity_or_occupancy",
        source_run=49001445831,snapshot=SNAPSHOT,weather_days=len(w),weather_fog_days=int(w.fog.eq(1).sum()),
        weather_stations=int(w.station.nunique()),primary=primary.to_dict("records"),
        tested_panels=int(r.status.eq("tested").sum()),
        candidate_contrasts_tested=int(sp.get("status",pd.Series(dtype=str)).eq("tested").sum()),
        warning="JST 09/15 observed fog vs both strong visibility days, not full-day organism exposure; recorded GBIF date assumed local. Matched station, month-year, weekend, temperature and wind, moisture sensitivity. No rain or observer identity control beyond incidence dedup; activity and detection remain inseparable. Conditional on any target-group recording; no unvisited days called absences. Reused historical biology, no independent species confirmation or p-values.")
    # pandas union columns include NaN for blocked cases; JSON null instead.
    rep["primary"]=[{k:(None if pd.isna(v) else v) for k,v in x.items()} for x in rep["primary"]]
    (out/"summary.json").write_text(json.dumps(rep,indent=2,allow_nan=False))
    print("DAILY_SUMMARY "+json.dumps(rep,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","plan","candidates","weather","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.plan,a.candidates,a.weather,a.out)
