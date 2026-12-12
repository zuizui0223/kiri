"""Join actual observed fog station rates with frozen GBIF snapshot in runner.
No raw or fine-scale biological locations leave runner; station proximity is
not a measurement of the organisms' own fog exposure.
"""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.fog_community import station_split,run_panels,CONTROLS
from scripts.japan_inverse_snapshot import connect,relation,plan,SNAPSHOT
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import climate,session

def load_stations(path,root):
    p=pd.read_csv(path,dtype={"station":str})
    p=p[p.annual_rate.notna()&p.annual_coverage.ge(.8)&p.annual_min_stratum_coverage.ge(.75)].copy()
    if len(p)!=104 or p.station.duplicated().any():
        raise ValueError("pinned V0.4 station count mismatch")
    p["fog"]=p.annual_rate
    q=station_split(p)
    # Use same 5arcmin baseline as archived field; additional geography terms.
    for n,k in (("temperature",1),("precipitation",12)):
        q[n]=sample(root/f"wc2.1_5m_bio_{k}.tif",q)
    q["usable"]=q.buffer_ok&np.isfinite(q[CONTROLS+["fog"]]).all(axis=1)&q.temperature.between(-90,65)&q.precipitation.between(0,20000)
    return q

def local_dem(sites,root):
    # Only 5arcmin cells in a conservative bounding square about each site.
    xy=set()
    for s in sites.itertuples():
        x=int(np.floor(s.lon*12));y=int(np.floor(s.lat*12))
        for i in range(x-3,x+4):
            for j in range(y-3,y+4):xy.add((i,j))
    a=pd.DataFrame(sorted(xy),columns=["ix","iy"])
    a["lon"]=(a.ix+.5)/12;a["lat"]=(a.iy+.5)/12
    a["dem"]=sample(root/"wc2.1_5m_elev.tif",a)
    return a[a.dem.between(-100,5000)][["ix","iy","dem"]]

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
        AND try_cast(year AS INTEGER) BETWEEN 2019 AND 2025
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
    SELECT dataset,grp,taxorder,sp,species,station,
      count(DISTINCT id) FILTER(WHERE dist+u<=5000) raw5,
      count(DISTINCT id) raw10,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE dist+u<=5000 AND observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs5,
      count(DISTINCT (observer,yy,mm,dd)) FILTER(WHERE observer IS NOT NULL
         AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) obs10
    FROM matched WHERE grp IS NOT NULL GROUP BY ALL
    """
    return c.execute(sql).fetchdf()

def run(station_csv,plan_json,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    m=json.loads(pathlib.Path(plan_json).read_text())
    urls=plan()
    if m["snapshot"]!=SNAPSHOT or m["partitions"]!=urls:raise ValueError("pinned snapshot plan")
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);s=session()
        climate_hash=climate(s,root);dem_hash=acquire_dem(s,root)
        sites=load_stations(station_csv,root);dem=local_dem(sites,root)
    print("STATION_INPUT "+json.dumps(dict(stations=len(sites),usable=int(sites.usable.sum()),
        split=sites.loc[sites.usable].split.value_counts().to_dict(),dem_cells=len(dem))),flush=True)
    c=connect();rel,_=relation(c,urls)
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    t=time.monotonic();g=fetch(c,rel);c.close()
    print("JOIN_SUMMARY "+json.dumps(dict(aggregate_rows=len(g),raw5=int(g.raw5.sum()),
        raw10=int(g.raw10.sum()),obs5=int(g.obs5.sum()),obs10=int(g.obs10.sum()),
        elapsed_s=round(time.monotonic()-t,1))),flush=True)
    names=g.groupby("sp").species.agg(lambda x:sorted(set(x))[0]).to_dict()
    results=[];species=[];summary=[]
    for weight,groups,label in [
        ("obs5",["dataset","grp"],"primary_observer_day_5km"),
        ("raw5",["dataset","grp"],"raw_5km"),
        ("obs10",["dataset","grp"],"observer_day_10km"),
        ("obs5",["dataset","grp","taxorder"],"observer_day_order_5km")]:
        a=g[g[weight]>0].copy()
        a["panel_id"]=a[groups].astype(str).agg("|".join,axis=1)
        a=a.rename(columns={weight:"n"})
        a=a.groupby(["panel_id","station","sp"],as_index=False).n.sum()
        if len(a):
            q=sites[sites.usable&sites.station.isin(a.station)].copy()
            r,sp=run_panels(a,q)
        else:r=sp=pd.DataFrame()
        r["analysis"]=label;sp["analysis"]=label
        if "sp" in sp:sp["species_name"]=sp.sp.map(names)
        results.append(r);species.append(sp)
        tested=r[r.status.eq("tested")] if "status" in r else r.iloc[:0]
        rep=dict(analysis=label,records_or_observer_days=int(a.n.sum()),species=int(a.sp.nunique()),
            sites=int(a.station.nunique()),panels=len(r),tested_panels=len(tested),
            blocked=r.loc[r.status.eq("blocked"),"reason"].value_counts().to_dict() if "status" in r else {},
            positive_community_panels=int(tested.get("community_increment",pd.Series(dtype=bool)).eq(True).sum()),
            species_contrasts=len(sp),
            exploratory_share_signals=int(sp.get("concordant_exploratory_share_signal",pd.Series(dtype=bool)).eq(True).sum()))
        summary.append(rep);print("COMMUNITY_PANEL_SUMMARY "+json.dumps(rep,allow_nan=False),flush=True)
    pd.concat(results,ignore_index=True).to_csv(out/"community_panels.csv",index=False)
    pd.concat(species,ignore_index=True).to_csv(out/"relative_share_contrasts.csv",index=False)
    report=dict(status="observed_station_fog_record_composition_only",station_source_run=49001445831,
        snapshot=SNAPSHOT,eligible_station_count=len(sites),buffered_climate_station_count=int(sites.usable.sum()),
        worldclim_sha256=climate_hash,elevation_sha256=dem_hash,models=summary,
        warning="Station 2024 four/day historical visibility fog label rate, not organism exposure or all-hour frequency; explicit-code negative coverage failed in V0.4. GBIF 2019–25 observer-day proxy, not abundance or occupancy. Coarse terrain similarity and station proximity do not establish microclimate. No per-species inference or PA confirmation; no raw locations or observer identifiers exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("COMMUNITY_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--plan",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();run(a.stations,a.plan,a.out)
