"""V0.13 exploratory compensation-shaped record share in the British Isles.
Reuses V0.10 biology; not an independent species validation.
"""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_precip_interaction import panel,BASE
from kiri.fog_community import station_split,CONTROLS
from scripts.global_fog_region_biology import partitions,GROUPS
from kiri.global_fog_regions import REGIONS
from scripts.japan_inverse_snapshot import connect,SNAPSHOT
from scripts.japan_station_community import local_dem
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import climate,session

ORIGINAL="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
REGION="british_isles"

def fetch(c,rel,region):
    w,e,s,n=REGIONS[region]
    sql=f"""
    WITH records AS (
      SELECT CAST(gbifid AS VARCHAR) id,CAST(datasetkey AS VARCHAR) dataset,
       CAST(specieskey AS VARCHAR) sp,CAST(species AS VARCHAR) species,
       CASE WHEN upper(phylum) IN ('BRYOPHYTA','MARCHANTIOPHYTA','ANTHOCEROTOPHYTA') AND upper(kingdom)='PLANTAE' THEN 'bryophytes'
            WHEN upper("class")='POLYPODIOPSIDA' AND upper(kingdom)='PLANTAE' THEN 'ferns'
            WHEN upper(phylum)='TRACHEOPHYTA' AND upper(kingdom)='PLANTAE' THEN 'vascular_other'
            WHEN upper("class")='LECANOROMYCETES' AND upper(kingdom)='FUNGI' THEN 'lecanoromycetes'
            WHEN upper(kingdom)='FUNGI' THEN 'fungi_other'
            WHEN upper("class")='INSECTA' THEN 'insects'
            WHEN upper("class")='AMPHIBIA' THEN 'amphibians'
            WHEN upper("class")='GASTROPODA' AND upper("order")='STYLOMMATOPHORA' THEN 'stylommatophora' END grp,
       decimallatitude lat,decimallongitude lon,coordinateuncertaintyinmeters u,
       nullif(trim(CAST(recordedby AS VARCHAR)),'') observer,
       try_cast(year AS INTEGER) yy,try_cast(month AS INTEGER) mm,try_cast(day AS INTEGER) dd
      FROM {rel}
      WHERE datasetkey='50c9509d-22c7-4a22-a47d-8c48425ef4a7' AND upper(occurrencestatus)='PRESENT' AND upper(basisofrecord)='HUMAN_OBSERVATION'
        AND try_cast(year AS INTEGER) BETWEEN 2019 AND 2025
        AND decimallatitude>={s} AND decimallatitude<{n}
        AND decimallongitude>={w} AND decimallongitude<{e}
        AND coordinateuncertaintyinmeters>0 AND coordinateuncertaintyinmeters<=500
        AND gbifid IS NOT NULL AND specieskey IS NOT NULL AND species IS NOT NULL AND datasetkey IS NOT NULL
        AND (upper(kingdom) IN ('PLANTAE','FUNGI') OR upper("class") IN ('INSECTA','AMPHIBIA','GASTROPODA'))
        AND NOT regexp_matches(upper(coalesce(CAST(issue AS VARCHAR),'')),
          'COORDINATE_INVALID|COORDINATE_OUT_OF_RANGE|ZERO_COORDINATE|COUNTRY_COORDINATE_MISMATCH|COORDINATE_REPROJECTION_FAILED')
        AND NOT regexp_matches(upper(coalesce(CAST(establishmentmeans AS VARCHAR),'')),'CULTIVATED|CAPTIVE|MANAGED')
    ), unique_records AS (
      SELECT DISTINCT * FROM records WHERE grp IS NOT NULL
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
      SELECT r.* FROM ranked r JOIN dem_table d
      ON d.ix=CAST(floor(r.lon*12) AS INTEGER) AND d.iy=CAST(floor(r.lat*12) AS INTEGER)
      WHERE rk=1 AND dist+u<=10000 AND (d2 IS NULL OR d2-dist>2*u)
        AND usable AND abs(d.dem-r.elevation)<=100
    )
    SELECT dataset,grp,sp,species,station,
      count(DISTINCT id) FILTER(WHERE dist+u<=5000) raw5,
      count(DISTINCT id) raw10,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000 AND observer IS NOT NULL
        AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs5,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE observer IS NOT NULL
        AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs10
    FROM matched GROUP BY ALL
    """
    return c.execute(sql).fetchdf()


def run(station_csv,old_csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    old=pd.read_csv(old_csv,dtype={"sp":str})
    old=old[old.concordant_exploratory_share_signal.eq(True)].copy()
    if old.sp.nunique()!=80 or len(old)!=104:
        raise ValueError("frozen V0.10 candidate roster mismatch")
    sites=pd.read_csv(station_csv,dtype={"station":str})
    if len(sites)!=128 or sites.station.duplicated().any() or sites.fog.notna().sum()!=91:
        raise ValueError("frozen station roster")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session();ch=climate(s,p);eh=acquire_dem(s,p)
        sites=station_split(sites)
        for name,k in (("temperature",1),("precipitation",12)):
            sites[name]=sample(p/f"wc2.1_5m_bio_{k}.tif",sites)
        sites["usable"]=sites.buffer_ok&sites.years_supported.ge(3)&np.isfinite(sites[CONTROLS+["fog"]]).all(axis=1)&sites.temperature.between(-90,65)&sites.precipitation.between(0,20000)
        dem=local_dem(sites,p)
    usable=sites[sites.usable].copy()
    usable["log_precipitation"]=np.log1p(usable.precipitation)
    if len(usable)!=48 or ch!="8099ed250162d4698b7dcbb1b85dd0c2a83e5db555ac76f626940cd4db2c2268" or eh!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":
        raise ValueError("frozen site/climate support differs")
    urls=partitions(REGION);c=connect()
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel,REGION);c.close()
    names=g.groupby("sp").species.agg(lambda x:sorted(set(x))[0]).to_dict()
    print("INTERACTION_JOIN "+json.dumps(dict(rows=len(g),species=int(g.sp.nunique()),sites=int(g.station.nunique()),
        elapsed_seconds=round(time.monotonic()-start,1)),allow_nan=False),flush=True)
    results=[];species=[]
    for weight,label in (("obs5","primary_observer_day_5km"),("raw5","raw_5km"),("obs10","observer_day_10km")):
        for group in GROUPS:
            q=g[g.grp.eq(group)&g[weight].gt(0)].copy()
            a=q.groupby(["station","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})
            r,rr=panel(a,usable)
            panel_id=ORIGINAL+"|"+group
            prior=old[old.panel_id.eq(panel_id)&old.analysis.eq(label)]
            for x in rr:
                x.update(species_name=names.get(x["sp"]),v010_exploratory_candidate=bool(x["sp"] in set(prior.sp)))
            rec=dict(analysis=label,panel_id=panel_id,records=int(a.n.sum()),species=int(a.sp.nunique()),
                prior_candidate_count=len(prior),relative_contrasts=len(rr),
                compensation_signals=sum(x["compensation_shaped_relative_signal"] for x in rr),**r)
            results.append(rec)
            species.extend(dict(analysis=label,panel_id=panel_id,**x) for x in rr)
            print("INTERACTION_PANEL "+json.dumps(rec,allow_nan=False),flush=True)
    pd.DataFrame(species,columns=["analysis","panel_id","sp","species_name","train_sites","test_sites",
        "low_rain_log_ratio_discovery","high_rain_log_ratio_discovery","low_rain_log_ratio_validation",
        "high_rain_log_ratio_validation","dry_minus_wet_discovery","dry_minus_wet_validation",
        "v010_exploratory_candidate","compensation_shaped_relative_signal"]).to_csv(out/"species_contrasts.csv",index=False)
    r=dict(status="exploratory_fog_rain_record_composition_not_occupancy",source_run=49015422983,region=REGION,
        snapshot=SNAPSHOT,station_count=len(usable),panels=results,tested=sum(x["status"]=="tested" for x in results),
        interaction_positive_panels=sum(bool(x.get("interaction",{}).get("positive",False)) for x in results),
        compensation_shaped_relative_signals=sum(x["compensation_signals"] for x in results),
        warning="British Isles selected post hoc because only V0.10 region had tested community panels. Same source and biological records, no independent species evidence. Fog-rain interaction in log species-to-pooled-other record odds, not occurrence or actual water compensation. Observed joint support necessary but not sufficient to establish causal isolation. No p-values, no confirmed taxa.")
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("INTERACTION_SUMMARY "+json.dumps({k:v for k,v in r.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--candidates",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.stations,a.candidates,a.out)
