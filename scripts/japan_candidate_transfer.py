"""Frozen V0.5 species candidates; temporal/source-disjoint relative-share checks."""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_candidate_transfer import evaluate
from scripts.japan_inverse_snapshot import connect,relation,plan,SNAPSHOT
from scripts.japan_station_community import load_stations,local_dem
from scripts.japan_inverse_environment import acquire_dem
from scripts.inverse_sdm_real_pilot import climate,session

ORIGINAL="50c9509d-22c7-4a22-a47d-8c48425ef4a7"
FAMILIES={"observer_day_10km":("obs10",None),"observer_day_order_5km":("obs5","Hemiptera")}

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
        AND (try_cast(year AS INTEGER) BETWEEN 2019 AND 2025 OR (try_cast(year AS INTEGER)=2026 AND try_cast(month AS INTEGER) BETWEEN 1 AND 8))
        AND upper("class")='INSECTA'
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
    SELECT dataset,grp,taxorder,sp,species,station,CASE WHEN yy=2026 THEN 'temporal_2026' ELSE 'historical' END AS cohort,
      count(DISTINCT id) FILTER(WHERE dist+u<=5000) raw5,
      count(DISTINCT id) raw10,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000 AND observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs5,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs10
    FROM matched WHERE grp IS NOT NULL GROUP BY ALL
    """
    return c.execute(sql).fetchdf()


def frozen(path):
    q=pd.read_csv(path,dtype={"sp":str})
    q=q[q.concordant_exploratory_share_signal.eq(True)].copy()
    q["original_direction"]=np.sign(q.discovery_log_share_change).astype(int)
    if len(q)!=31 or q.sp.nunique()!=29 or q.duplicated(["analysis","sp"]).any():
        raise ValueError("V0.5 candidate family mismatch")
    if set(q.analysis)!=set(FAMILIES) or not np.array_equal(np.sign(q.validation_log_share_change),q.original_direction):
        raise ValueError("V0.5 sign mismatch")
    return q

def run(station_csv,plan_json,candidate_csv,multi_csv,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    cands=frozen(candidate_csv)
    m=json.loads(pathlib.Path(plan_json).read_text());urls=plan()
    if m["snapshot"]!=SNAPSHOT or m["partitions"]!=urls:raise ValueError("pinned snapshot plan mismatch")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session();climate(s,p);acquire_dem(s,p)
        sites=load_stations(station_csv,p);dem=local_dem(sites,p)
    sites["fog_2024"]=sites.fog
    exposures=["fog_2024"]
    if multi_csv:
        q=pd.read_csv(multi_csv,dtype={"station":str})
        if len(q)!=104 or q.station.duplicated().any() or set(q.station)!=set(sites.station):
            raise ValueError("multiyear station mismatch")
        q=q[["station","fog_multiyear","years_supported"]]
        sites=sites.merge(q,on="station",validate="one_to_one")
        exposures.append("fog_multiyear")
    # Keep original 104-site nearest-station assignment, not nearest after exclusions.
    c=connect();rel,_=relation(c,urls)
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]]);c.register("dem_table",dem)
    t=time.monotonic();g=fetch(c,rel);c.close()
    print("TRANSFER_JOIN "+json.dumps(dict(rows=len(g),datasets=int(g.dataset.nunique()),elapsed_s=round(time.monotonic()-t,1))),flush=True)
    results=[];summary=[]
    for family,(weight,order) in FAMILIES.items():
        f=cands[cands.analysis.eq(family)].copy()
        pool=g[g.grp.eq("insects")&g[weight].gt(0)].copy()
        if order:pool=pool[pool.taxorder.eq(order)]
        tasks=[("historical_same_dataset",ORIGINAL,pool[pool.cohort.eq("historical")&pool.dataset.eq(ORIGINAL)]),
               ("temporal_2026_same_dataset",ORIGINAL,pool[pool.cohort.eq("temporal_2026")&pool.dataset.eq(ORIGINAL)])]
        for dataset,q in pool[pool.cohort.eq("historical")&pool.dataset.ne(ORIGINAL)].groupby("dataset"):
            tasks.append(("historical_other_dataset",str(dataset),q))
        for scope,dataset,q in tasks:
            a=q.groupby(["station","sp"],as_index=False)[weight].sum().rename(columns={weight:"n"})
            r=evaluate(a,sites[sites.usable].copy(),f,exposures)
            r["family"]=family;r["scope"]=scope;r["dataset"]=dataset
            results.append(r)
            rep=dict(family=family,scope=scope,dataset=dataset,counts=int(a.n.sum()),
                species=int(a.sp.nunique()),sites=int(a.station.nunique()),candidate_family=len(f),
                candidate_observed=int(f.sp.isin(a.sp).sum()),tested=int(r.status.eq("tested").sum()),
                agreed_all=int(r.get("all_exposures_direction_and_prediction",pd.Series(dtype=bool)).eq(True).sum()),
                blocked=r.loc[r.status.eq("blocked"),"reason"].value_counts().to_dict(),
                per_exposure={k:dict(direction=int(r.get(k+"_direction_agrees",pd.Series(dtype=bool)).eq(True).sum()),
                    direction_and_prediction=int(r.get(k+"_direction_and_prediction",pd.Series(dtype=bool)).eq(True).sum())) for k in exposures})
            summary.append(rep)
            print("TRANSFER_PANEL "+json.dumps(rep,allow_nan=False),flush=True)
    z=pd.concat(results,ignore_index=True);z.to_csv(out/"frozen_candidate_transfer.csv",index=False)
    report=dict(status="relative_share_candidate_transfer_not_occupancy",snapshot=SNAPSHOT,
        source_run=49010232959,frozen_candidate_contrasts=len(cands),frozen_species=int(cands.sp.nunique()),
        exposures=exposures,panels=summary,
        warning="Historical same dataset is reused evidence, not independent. 2026 Jan-Aug is unseen observation dates, not necessarily new observers and only partial year. Other dataset is source-disjoint only, duplicate biological observations unverified. Binary relative share differs from original multiclass and is detection-sensitive; no species confirmation or p-values.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("TRANSFER_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("stations","plan","candidates","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--multiyear");a=p.parse_args()
    run(a.stations,a.plan,a.candidates,a.multiyear,a.out)
