"""V0.36 re-audit the 14 retained V0.25 rows / 12 taxa on recorder-day frequency."""
import argparse,json,pathlib,tempfile,time,zipfile
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import one
from kiri.fog_observer_holdout import audit
from kiri.fog_candidate_frequency import evaluate
from kiri.global_fog_regions import REGIONS
from scripts.global_fog_paired_biology import plan,partitions,connect,local_dem,SNAPSHOT
from scripts.pinned_uk_rasters import acquire,SOURCES
from scripts.fog_paired_observer_holdout import aggregate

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
        AND try_cast(year AS INTEGER) BETWEEN 2019 AND 2026
        AND try_cast(month AS INTEGER) BETWEEN 1 AND 8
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
    ),
    valid AS (
      SELECT *,lower(regexp_replace(trim(observer),'[[:space:]]+',' ','g')) AS observer_key
      FROM matched WHERE observer IS NOT NULL
        AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL
    ), observed_history AS (
      SELECT DISTINCT observer_key FROM valid WHERE yy<2026
    ), classified AS (
      SELECT v.*,CASE WHEN yy<2026 THEN 'historical'
        WHEN h.observer_key IS NULL THEN 'new_string'
        ELSE 'returning_string' END AS cohort
      FROM valid v LEFT JOIN observed_history h ON v.observer_key=h.observer_key
    )
    , insect_incidence AS (
      SELECT DISTINCT sp,species,station,cohort,observer,yy,mm,dd
      FROM classified WHERE grp='insects'
    )
    SELECT sp,species,station,cohort,GROUPING(sp) AS is_group_total,
      count(DISTINCT (observer,yy,mm,dd)) AS n
    FROM insect_incidence
    GROUP BY GROUPING SETS ((sp,species,station,cohort),(station,cohort))
    """
    return c.execute(sql).fetchdf()

def run(stations,pairs,prior,observer,cache,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    region="british_isles";plans=plan(pairs,region)
    w=pd.read_csv(stations,dtype={"station":str})
    keys=set().union(*(set(q.high)|set(q.low) for q in plans.values()))
    if len(w)!=128 or w.station.duplicated().any() or not keys<=set(w.station):
        raise ValueError("V0.25 weather roster")
    w["usable"]=w.station.isin(keys)
    original=pd.read_csv(pathlib.Path(prior)/"species_pair_contrasts.csv",dtype={"sp":str})
    if len(original)!=3661 or int(original.replicated_pair_share_signal.sum())!=333:
        raise ValueError("V0.14 source family")
    old=pd.read_csv(pathlib.Path(observer)/"frozen_candidate_observer_sensitivity.csv",dtype={"sp":str})
    old=old[old.group.eq("insects")&old.radius_km.eq(10)&old.cohort.eq("new_string")].copy()
    targets=old[old.retained.eq(True)].copy()
    if len(targets)!=14 or targets.sp.nunique()!=12 or set(targets.scheme)!={"annual_climate","annual_climate_strong"}:
        raise ValueError("frozen V0.25 candidate roster")
    archive=acquire(cache,"elev.zip")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)
        with zipfile.ZipFile(archive) as z:
            name=SOURCES["elev.zip"][2][0]
            member=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==name]
            if len(member)!=1:raise ValueError("DEM member")
            (p/name).write_bytes(z.read(member[0]))
        dem=local_dem(w[w.usable],p)
    print("FREQUENCY_PLAN "+json.dumps(dict(candidate_rows=len(targets),taxa=targets.sp.nunique(),weather_stations=len(keys),dem_cells=len(dem))),flush=True)
    c=connect();urls=partitions(region)
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",w[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel,region);c.close()
    if not set(g.station)<=keys or not set(g.cohort)<={"historical","new_string","returning_string"}:
        raise ValueError("query keys")
    totals=g[g.is_group_total.eq(1)].copy()
    if totals.duplicated(["station","cohort"]).any():raise ValueError("duplicate day denominator")
    g=g[g.is_group_total.eq(0)].copy()
    if g[["sp","species"]].isna().any(axis=None):raise ValueError("missing species key")
    g["obs10"]=g.n
    print("FREQUENCY_JOIN "+json.dumps(dict(rows=len(g),denominators=len(totals),seconds=round(time.monotonic()-start,1))),flush=True)
    rows=[];panels=[]
    for scheme in ("annual_climate","annual_climate_strong"):
        p=plans[scheme];ss=set(p.high)|set(p.low)
        a=g[g.station.isin(ss)];q=totals[totals.station.isin(ss)]
        h=aggregate(a[a.cohort.eq("historical")],"obs10")
        n=aggregate(a[a.cohort.ne("historical")],"obs10")
        sub=aggregate(a[a.cohort.eq("new_string")],"obs10")
        hd=q[q.cohort.eq("historical")][["station","n"]].rename(columns={"n":"days"})
        nd=q[q.cohort.eq("new_string")][["station","n"]].rename(columns={"n":"days"})
        prior_panel=original[original.scheme.eq(scheme)&original.radius_km.eq(10)&original.group.eq("insects")]
        res,vals=one(p,h,n,set())
        v=pd.DataFrame(vals).merge(prior_panel,on="sp",suffixes=("","_prior"),validate="one_to_one")
        if res["status"]!="tested" or len(v)!=len(vals) or len(v)!=len(prior_panel):
            raise ValueError("original composition family replay")
        for col in ("historical_mean_share_difference","new_mean_share_difference"):
            if not np.allclose(v[col],v[col+"_prior"],atol=1e-11,rtol=1e-9):
                raise ValueError("V0.14 effect replay")
        if not v.replicated_pair_share_signal.eq(v.replicated_pair_share_signal_prior).all():raise ValueError("V0.14 flag replay")
        report,rr=audit(p,h,n,sub,prior_panel)
        o=old[old.scheme.eq(scheme)].copy()
        check=pd.DataFrame(rr).merge(o,on="sp",suffixes=("","_prior"),validate="one_to_one")
        if len(check)!=len(rr) or len(check)!=len(o) or not check.retained.eq(check.retained_prior).all():
            raise ValueError("V0.25 entire candidate roster replay")
        for col in ("historical_mean","subset_mean","all_new_same_pairs_mean"):
            if not np.allclose(check[col],check[col+"_prior"],atol=1e-11,rtol=1e-9):raise ValueError("V0.25 effect replay")
        expected=12 if scheme=="annual_climate" else 8
        if report["subset_common_pairs"]!=expected or not report["subset_pair_excluded"]["positive"]:
            raise ValueError("V0.25 common-pair and projection replay")
        r,meta=evaluate(p,h,n,sub,hd,nd,targets[targets.scheme.eq(scheme)])
        panel=dict(scheme=scheme,**meta)
        panels.append(panel);print("FREQUENCY_PANEL "+json.dumps(panel,allow_nan=False),flush=True)
        for v in r:
            v["scheme"]=scheme;rows.append(v)
            print("FREQUENCY_CANDIDATE "+json.dumps(v,allow_nan=False),flush=True)
    if len(rows)!=14:raise ValueError("frozen denominator")
    retained={r["sp"] for r in rows if r.get("frequency_direction_retained")}
    deletion={r["sp"] for r in rows if r.get("all_pair_deletion_direction_retained")}
    report=dict(status="same_recorder_pool_frequency_sensitivity",source_runs=[49043644071,49064826359],
        snapshot=SNAPSHOT,candidate_rows=len(rows),unique_taxa=12,panels=panels,
        retained_unique_taxa=len(retained),deletion_retained_unique_taxa=len(deletion),candidates=rows,
        warning="Observer-day conditional recording frequency, not denominator-free population density. Original same-source, same pairs, historical/new recorder-string cohorts, no new independent confirmation. No biological response selected by frequency; only frozen rows. V0.14 and V0.25 effects replayed before changed estimand. No recorder identities, station-level biological counts or locations exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("FREQUENCY_SUMMARY "+json.dumps({k:v for k,v in report.items() if k!="candidates"},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","pairs","prior","observer","cache","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.stations,a.pairs,a.prior,a.observer,a.cache,a.out)
