"""Matched station pairs, stable observed fog contrast and unseen 2026 dates."""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_paired_biology import oriented_pairs,one
from kiri.global_fog_regions import REGIONS
from scripts.global_fog_region_biology import partitions,GROUPS
from scripts.japan_inverse_snapshot import connect,SNAPSHOT
from scripts.japan_station_community import local_dem
from scripts.japan_inverse_environment import acquire_dem
from scripts.inverse_sdm_real_pilot import session

ORIGINAL="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
SCHEMES=(("annual_climate",False),("annual_plus_seasonality",False),("annual_climate",True))
EXPECTED={"annual_climate":(62,52,30),"annual_plus_seasonality":(62,50,27)}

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
    )
    SELECT dataset,grp,sp,species,station,CASE WHEN yy=2026 THEN 'new' ELSE 'historical' END AS period,
      count(DISTINCT id) FILTER(WHERE dist+u<=5000) raw5,
      count(DISTINCT id) raw10,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000 AND observer IS NOT NULL
        AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs5,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE observer IS NOT NULL
        AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs10
    FROM matched GROUP BY ALL
    """
    return c.execute(sql).fetchdf()



def plan(root,region):
    p={}
    for scheme,strong in SCHEMES:
        z=pd.read_csv(pathlib.Path(root)/(scheme+"_pairs.csv"),dtype={"a":str,"b":str})
        n,n0,n1=EXPECTED[scheme]
        if len(z)!=n or len(oriented_pairs(z))!=n0 or len(oriented_pairs(z,True))!=n1:
            raise ValueError("V0.12 weather pair denominator mismatch")
        q=oriented_pairs(z,strong)
        p[scheme+("_strong" if strong else "")]=q[q.study_region.eq(region)].copy()
    return p

def run(region,station_csv,pair_root,candidate_csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=plan(pair_root,region)
    sites=pd.read_csv(station_csv,dtype={"station":str})
    if sites.station.duplicated().any():raise ValueError("duplicate station roster")
    ids=set().union(*(set(q.high)|set(q.low) for q in p.values()))
    if not ids<=set(sites.station):raise ValueError("pair station not in original roster")
    if not sites.loc[sites.station.isin(ids),["2021","2022","2023","2024"]].notna().all(axis=None):
        raise ValueError("paired station missing weather years")
    cands=pd.read_csv(candidate_csv,dtype={"sp":str})
    cands=cands[cands.concordant_exploratory_share_signal.eq(True)]
    if len(cands)!=104 or cands.sp.nunique()!=80:raise ValueError("V0.10 candidate list mismatch")
    sites["usable"]=sites.station.isin(ids)
    def finish(report):
        report.update(region=region,snapshot=SNAPSHOT,source_runs=[49015422983,49017050538],
            warning="Observed station rates, not organism exposure. Historical and 2026 Jan-Aug GBIF dates, same source and catchments; date holdout not observer-disjoint, no full August guarantee. Weather stable-pair selection is independent of biological outcomes but conditions on later weather. Pair share changes remain compositional/detection-sensitive, not occupancy, true fog adaptation, or causal effects.")
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("PAIRED_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
    print("PAIRED_PLAN "+json.dumps(dict(region=region,weather_pairs={k:len(q) for k,q in p.items()},stations=len(ids))),flush=True)
    if not ids:
        finish(dict(status="blocked_weather_pairs",panels=[]));return
    with tempfile.TemporaryDirectory() as tmp:
        d=pathlib.Path(tmp);eh=acquire_dem(session(),d)
        if eh!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest changed")
        dem=local_dem(sites[sites.usable],d)
    c=connect();urls=partitions(region)
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel,region);c.close()
    if not set(g.station)<=ids or not set(g.period)<={"historical","new"}:raise ValueError("unexpected record join")
    print("PAIRED_JOIN "+json.dumps(dict(region=region,rows=len(g),species=int(g.sp.nunique()),stations=int(g.station.nunique()),seconds=round(time.monotonic()-start,1))),flush=True)
    names=g.groupby("sp").species.agg(lambda x:sorted(set(x))[0]).to_dict()
    panels=[];sp=[]
    for scheme,z in p.items():
        ss=set(z.high)|set(z.low)
        for radius,weight in ((5,"obs5"),(10,"obs10")):
            for grp in GROUPS:
                a=g[g.grp.eq(grp)&g[weight].gt(0)&g.station.isin(ss)].copy()
                a=a.groupby(["period","station","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})
                h=a[a.period.eq("historical")];n=a[a.period.eq("new")]
                prior=cands[cands.panel_id.eq(ORIGINAL+"|"+grp)]
                report,rows=one(z,h,n,set(prior.sp))
                result=dict(scheme=scheme,radius_km=radius,group=grp,prior_unique_candidates=int(prior.sp.nunique()),
                    species_contrasts=len(rows),replicated_relative_signals=sum(x["replicated_pair_share_signal"] for x in rows),**report)
                panels.append(result)
                print("PAIRED_PANEL "+json.dumps(dict(region=region,**result),allow_nan=False),flush=True)
                sp.extend(dict(study_region=region,scheme=scheme,radius_km=radius,group=grp,species_name=names.get(x["sp"]),**x) for x in rows)
    pd.DataFrame(sp).to_csv(out/"species_pair_contrasts.csv",index=False)
    finish(dict(status="paired_relative_record_composition",panels=panels,
                tested=sum(x["status"]=="tested" for x in panels),
                temporal_positive=sum(bool(x.get("temporal_community_concordance",False)) for x in panels),
                relative_signals=sum(x["replicated_relative_signals"] for x in panels)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--region",choices=REGIONS,required=True)
    for k in ("stations","pairs","candidates","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.region,a.stations,a.pairs,a.candidates,a.out)
