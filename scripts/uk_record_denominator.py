"""V0.33 GBIF recording denominators on the exact V0.32 weather geography.

No survey coordinates, recorder strings or raw occurrence rows exported.
"""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_record_denominator import FOCUS,contrast
from kiri.fog_paired_biology import oriented_pairs
from scripts.global_fog_region_biology import partitions
from scripts.japan_inverse_snapshot import connect,SNAPSHOT
from scripts.uk_alternative_rasters import survey_elevations

GROUPS=("insects","lepidoptera","nymphalidae")

def fetch(c,rel,stations):
    # Bounding boxes over the frozen target endpoints before the all-station
    # nearest lookup; 10km + uncertainty and nearest ambiguity checked later.
    boxes=" OR ".join(f"(decimallatitude BETWEEN {s.lat-.15:.8f} AND {s.lat+.15:.8f} AND decimallongitude BETWEEN {s.lon-.25:.8f} AND {s.lon+.25:.8f})" for s in stations.itertuples(index=False))
    sql=f"""
    WITH raw AS (
      SELECT DISTINCT CAST(gbifid AS VARCHAR) id,CAST(specieskey AS VARCHAR) sp,
        CAST(species AS VARCHAR) AS species_name,upper(CAST("order" AS VARCHAR)) AS taxorder,
        upper(CAST("family" AS VARCHAR)) AS taxfamily,
        decimallatitude lat,decimallongitude lon,coordinateuncertaintyinmeters u,
        nullif(trim(CAST(recordedby AS VARCHAR)),'') observer,
        try_cast(year AS INTEGER) yy,try_cast(month AS INTEGER) mm,try_cast(day AS INTEGER) dd
      FROM {rel}
      WHERE datasetkey='50c9509d-22c7-4a22-a47d-8c48425ef4a7'
        AND upper(occurrencestatus)='PRESENT' AND upper(basisofrecord)='HUMAN_OBSERVATION'
        AND upper("class")='INSECTA' AND try_cast(year AS INTEGER) BETWEEN 2021 AND 2024
        AND coordinateuncertaintyinmeters>0 AND coordinateuncertaintyinmeters<=500
        AND gbifid IS NOT NULL AND specieskey IS NOT NULL AND species IS NOT NULL
        AND NOT regexp_matches(upper(coalesce(CAST(issue AS VARCHAR),'')),
          'COORDINATE_INVALID|COORDINATE_OUT_OF_RANGE|ZERO_COORDINATE|COUNTRY_COORDINATE_MISMATCH|COORDINATE_REPROJECTION_FAILED')
        AND NOT regexp_matches(upper(coalesce(CAST(establishmentmeans AS VARCHAR),'')),'CULTIVATED|CAPTIVE|MANAGED')
        AND ({boxes})
    ), unique_records AS (
      SELECT * FROM raw QUALIFY count(*) OVER(PARTITION BY id)=1
    ), valid AS (
      SELECT * FROM unique_records WHERE observer IS NOT NULL AND
         try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL
    ), distances AS (
      SELECT r.*,s.station,s.elevation,s.usable,
        2*6371000*asin(sqrt(least(1.0,pow(sin(radians(r.lat-s.lat)/2),2)
         +cos(radians(r.lat))*cos(radians(s.lat))*pow(sin(radians(r.lon-s.lon)/2),2)))) dist
      FROM valid r JOIN station_table s
        ON abs(r.lat-s.lat)<=.15 AND abs(r.lon-s.lon)<=.25
    ), ranked AS (
      SELECT *,row_number() OVER(PARTITION BY id ORDER BY dist,station) rk,
         lead(dist) OVER(PARTITION BY id ORDER BY dist,station) d2
      FROM distances WHERE dist<=11000
    ), matched AS (
      SELECT r.* FROM ranked r JOIN dem_table d
        ON d.ix=CAST(floor(r.lon*12) AS INTEGER) AND d.iy=CAST(floor(r.lat*12) AS INTEGER)
      WHERE rk=1 AND usable AND dist+u<=10000 AND (d2 IS NULL OR d2-dist>2*u)
        AND abs(d.dem-r.elevation)<=100
    ), incidence AS (
      SELECT DISTINCT station,sp,species_name,taxorder,taxfamily,observer,yy,mm,dd
      FROM matched
    ), focal_keys AS (
      SELECT count(DISTINCT sp) FILTER(WHERE species_name='Aphantopus hyperantus') AS global_keys_a,
        count(DISTINCT sp) FILTER(WHERE species_name='Maniola jurtina') AS global_keys_m FROM incidence
    ), calendar AS (
      SELECT i.*,w.window_id,CASE WHEN yy<=2022 THEN 'early' ELSE 'late' END AS phase_id
      FROM incidence i CROSS JOIN (VALUES ('annual'),('jan_aug')) w(window_id)
      WHERE w.window_id='annual' OR mm<=8
    ), grouped AS (
      SELECT i.*,g.grp
      FROM calendar i CROSS JOIN (VALUES ('insects'),('lepidoptera'),('nymphalidae')) g(grp)
      WHERE g.grp='insects' OR (g.grp='lepidoptera' AND taxorder='LEPIDOPTERA')
        OR (g.grp='nymphalidae' AND taxfamily='NYMPHALIDAE')
    )
    SELECT station,phase_id AS "period",window_id AS "window",grp,
      count(DISTINCT (sp,observer,yy,mm,dd)) AS "total",
      count(DISTINCT (observer,yy,mm,dd)) AS "days",
      count(DISTINCT (sp,observer,yy,mm,dd)) FILTER(WHERE species_name='Aphantopus hyperantus') AS "focal_a",
      count(DISTINCT (sp,observer,yy,mm,dd)) FILTER(WHERE species_name='Maniola jurtina') AS "focal_m",
      count(DISTINCT sp) FILTER(WHERE species_name='Aphantopus hyperantus') AS "keys_a",
      count(DISTINCT sp) FILTER(WHERE species_name='Maniola jurtina') AS "keys_m",
      global_keys_a,global_keys_m
    FROM grouped CROSS JOIN focal_keys GROUP BY ALL
    """
    return c.execute(sql).fetchdf()

def run(stationpath,jointpath,oldpairpath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    joint=pathlib.Path(jointpath)
    def readpair(p):return pd.read_csv(p,dtype={"a":str,"b":str})
    p=oriented_pairs(readpair(joint/"seasonal_stable_weather_weather_pairs.csv"))
    a=oriented_pairs(readpair(joint/"annual_stable_weather_weather_pairs.csv"))
    if len(p)!=6 or set(zip(p.a,p.b))!=set(zip(a.a,a.b)):
        raise ValueError("V0.32 frozen pair keys")
    original=pathlib.Path(oldpairpath)
    overlap=[]
    for scheme,fn in (("annual","annual_climate_pairs.csv"),("seasonal","annual_plus_seasonality_pairs.csv")):
        q=oriented_pairs(readpair(original/fn))
        q=q[q.study_region.eq("british_isles")]
        overlap.append(dict(scheme=scheme,common_pairs=len(set(zip(p.a,p.b))&set(zip(q.a,q.b))),
            common_endpoints=len((set(p.a)|set(p.b))&(set(q.a)|set(q.b)))))
    if any(x["common_pairs"]!=0 or x["common_endpoints"]!=4 for x in overlap):raise ValueError("pair overlap replay")
    w=pd.read_csv(stationpath,dtype={"station":str})
    if len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.19 station roster")
    ids=set(p.high)|set(p.low)
    if len(ids)!=12 or not ids<=set(w.station):raise ValueError("frozen endpoints")
    w["usable"]=w.station.isin(ids)
    target=w[w.usable].copy()
    xy=set()
    for s in target.itertuples(index=False):
        i,j=int(np.floor(s.lon*12)),int(np.floor(s.lat*12))
        xy.update((x,y) for x in range(i-3,i+4) for y in range(j-3,j+4))
    cells=pd.DataFrame(sorted(xy),columns=["ix","iy"])
    cells["lon"]=(cells.ix+.5)/12;cells["lat"]=(cells.iy+.5)/12
    with tempfile.TemporaryDirectory() as tmp:
        cells["dem"],ledger=survey_elevations(cells,pathlib.Path(tmp))
    (out/"public_dem_ledger.json").write_text(json.dumps(ledger,indent=2,allow_nan=False))
    # Every cell that can contain a point within 10km must have supported DEM.
    # Bounding cells farther from an endpoint than a conservative 10km plus
    # cell diagonal (7km) cannot affect matching.
    from kiri.fog_climate_contrast import distance
    needed=np.array([min(distance(s.lat,s.lon,r.lat,r.lon) for s in target.itertuples(index=False))<=17
        for r in cells.itertuples(index=False)])
    if not cells.loc[needed,"dem"].notna().all():
        raise ValueError("target catchment DEM coverage incomplete")
    d=cells[cells.dem.notna()][["ix","iy","dem"]].copy()
    print("DENOMINATOR_PLAN "+json.dumps(dict(pairs=len(p),endpoints=len(ids),dem_cells=len(d),overlap=overlap)),flush=True)
    c=connect()
    urls=partitions("british_isles")
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",w[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",d)
    start=time.monotonic()
    z=fetch(c,rel,target);c.close()
    if not set(z.station)<=ids or not set(z.grp)<=set(GROUPS):raise ValueError("unexpected snapshot join")
    if z.duplicated(["station","period","window","grp"]).any():raise ValueError("duplicate aggregate")
    if z[["keys_a","keys_m","global_keys_a","global_keys_m"]].gt(1).any(axis=None):raise ValueError("ambiguous focal species keys")
    # Do not export station-level biological aggregates.
    print("DENOMINATOR_JOIN "+json.dumps(dict(aggregate_rows=len(z),seconds=round(time.monotonic()-start,1))),flush=True)
    rows=[]
    for name,col in zip(FOCUS,["focal_a","focal_m"]):
        rows.append(z[["station","period","window","grp","total","days",col]].rename(columns={"grp":"group",col:"n"}).assign(sp=name))
    q=pd.concat(rows,ignore_index=True)
    panels=[]
    for window in ("annual","jan_aug"):
        for period in ("early","late"):
            for grp in GROUPS:
                for sp in FOCUS:
                    r=contrast(q,p,grp,sp,period,window)
                    panels.append(r)
                    print("DENOMINATOR_PANEL "+json.dumps(r,allow_nan=False),flush=True)
    summary=dict(status="same_weather_geography_record_denominator_sensitivity",
        source_runs=[49075722147,49017050538],snapshot=SNAPSHOT,weather_pairs=6,
        original_pair_overlap=overlap,panels=panels,
        warning="Same station catchments and years as V0.32, not same individual transect routes, season coverage or observers. Same GBIF source as V0.14, distinct nearest roster and Copernicus DSM sensitivity. All recorder-day quantities are conditional on recording, not abundance, effort-corrected density or true absences. Positive focal on both endpoints required for log identity; zero recorded focal is only zero recording. Partial support reported, no six-pair biological comparison if fewer than six. This post-diagnostic decomposition cannot establish cause, no p-values, no new candidate discovery.")
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
    print("DENOMINATOR_SUMMARY "+json.dumps({k:v for k,v in summary.items() if k!="panels"}),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","joint","old-pairs","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.joint,a.old_pairs,a.out)
