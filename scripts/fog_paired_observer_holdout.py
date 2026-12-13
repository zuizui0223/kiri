"""Reconstruct V0.14 exact historical panels and test new recorder strings.
No observer identity, raw coordinate, or species-station table is exported.
"""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import one
from kiri.fog_observer_holdout import audit
from kiri.global_fog_regions import REGIONS
from scripts.global_fog_paired_biology import plan,partitions,connect,local_dem,acquire_dem,session,SNAPSHOT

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
    SELECT dataset,grp,sp,species,station,cohort,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000) obs5,
      count(DISTINCT (observer,yy,mm,dd)) obs10
    FROM classified GROUP BY ALL
    """
    return c.execute(sql).fetchdf()


def aggregate(g,weight):
    a=g[g[weight].gt(0)]
    return a.groupby(["station","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})

def run(region,stationpath,pairroot,priorpath,summarypath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=plan(pairroot,region)
    w=pd.read_csv(stationpath,dtype={"station":str})
    ids=set().union(*(set(q.high)|set(q.low) for q in p.values()))
    if w.station.duplicated().any() or not ids<=set(w.station):raise ValueError("station roster")
    w["usable"]=w.station.isin(ids)
    prior=pd.read_csv(priorpath,dtype={"sp":str})
    old=json.loads(pathlib.Path(summarypath).read_text())
    if old["region"]!=region:raise ValueError("prior region")
    expected={"british_isles":(12,3661,333),"western_iberia":(1,122,20)}
    ne,nr,nc=expected[region]
    if old["tested"]!=ne or len(prior)!=nr or int(prior.replicated_pair_share_signal.sum())!=nc:
        raise ValueError("prior family")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp)
        if acquire_dem(session(),root)!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":
            raise ValueError("DEM digest")
        dem=local_dem(w[w.usable],root)
    c=connect();urls=partitions(region)
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",w[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel,region);c.close()
    if not set(g.station)<=ids or not set(g.cohort)<={"historical","new_string","returning_string"}:raise ValueError("join keys")
    print("OBSERVER_JOIN "+json.dumps(dict(region=region,rows=len(g),seconds=round(time.monotonic()-start,1))),flush=True)
    reports=[];rows=[];replay=0
    for meta in old["panels"]:
        if meta["status"]!="tested":continue
        scheme=meta["scheme"];radius=meta["radius_km"];grp=meta["group"];z=p[scheme]
        ss=set(z.high)|set(z.low)
        a=g[g.grp.eq(grp)&g.station.isin(ss)]
        weight="obs"+str(radius)
        h=aggregate(a[a.cohort.eq("historical")],weight)
        n=aggregate(a[a.cohort.ne("historical")],weight)
        q=prior[prior.scheme.eq(scheme)&prior.radius_km.eq(radius)&prior.group.eq(grp)].copy()
        report,v=one(z,h,n,set())
        if report["status"]!="tested" or report["historical_records"]!=meta["historical_records"] or report["new_records"]!=meta["new_records"] or report["common_pairs"]!=meta["common_pairs"]:
            raise ValueError("original panel denominator replay")
        r=pd.DataFrame(v).merge(q,on="sp",suffixes=("","_prior"),validate="one_to_one")
        if len(r)!=len(q) or len(v)!=len(q):raise ValueError("class family replay")
        for col in ("historical_mean_share_difference","new_mean_share_difference"):
            if not np.allclose(r[col],r[col+"_prior"],atol=1e-11,rtol=1e-9):raise ValueError("share replay")
        if not r.replicated_pair_share_signal.eq(r.replicated_pair_share_signal_prior).all():raise ValueError("candidate replay")
        replay+=1
        # New-only is primary. Returning-only is a descriptive comparator,
        # not independent and not a replacement if new-only lacks support.
        for cohort in ("new_string","returning_string"):
            subset=aggregate(a[a.cohort.eq(cohort)],weight)
            r,rr=audit(z,h,n,subset,q)
            key=dict(region=region,scheme=scheme,radius_km=radius,group=grp,cohort=cohort)
            res=dict(**key,**r)
            reports.append(res);print("OBSERVER_PANEL "+json.dumps(res,allow_nan=False),flush=True)
            names=q.set_index("sp").species_name.to_dict()
            rows.extend(dict(**key,species_name=names.get(x["sp"]),**x) for x in rr)
    if replay!=ne:raise ValueError("replay panel count")
    pd.DataFrame(rows,columns=None if rows else ["sp","retained"]).to_csv(out/"frozen_candidate_observer_sensitivity.csv",index=False)
    new=[x for x in reports if x["cohort"]=="new_string"]
    result=dict(region=region,status="observer_string_sensitivity_not_independent_survey",source_run=49043644071,
        replayed_panels=replay,new_string_tested=sum(x["status"]=="tested" for x in new),
        new_string_positive=sum(bool(x.get("subset_projection",{}).get("positive",False)) for x in new),
        new_string_pair_excluded_positive=sum(bool(x.get("subset_pair_excluded",{}).get("positive",False)) for x in new),
        retained_candidate_rows=sum(x.get("retained",0) for x in new),panels=reports,
        warning="Normalized recordedBy string unseen in earlier matched records (all taxonomic groups and original paired catchments in each region), not proof of independent persons/accounts. Historical observation windows and same source remain; observer aliases, effort, habitat and geography may confound. Frozen historical classes selected using all historical pairs, pair deletion refits the vector but not class discovery. New-only subset conditional on group recording support. All-new comparator evaluated on identical pairs. No new candidate discovery, no p-values or occupancy/physiological claims.")
    (out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print("OBSERVER_SUMMARY "+json.dumps({k:v for k,v in result.items() if k!="panels"},allow_nan=False),flush=True)

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--region",choices=("british_isles","western_iberia"),required=True)
    for k in ("stations","pairs","prior","summary","out"):a.add_argument("--"+k,required=True)
    q=a.parse_args();run(q.region,q.stations,q.pairs,q.prior,q.summary,q.out)
