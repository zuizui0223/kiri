"""GBIF recording-composition discovery near independently observed stations.
Regional pilots, not a global raster, occupancy, or physiological adaptation.
"""
import argparse,json,pathlib,tempfile,time
import numpy as np
import pandas as pd
from kiri.global_fog_regions import REGIONS
from kiri.fog_community import station_split,run_panels,CONTROLS
from scripts.japan_inverse_snapshot import connect,ROOT,SNAPSHOT
from scripts.japan_station_community import local_dem
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import climate,session

GROUPS=("vascular_other","ferns","bryophytes","fungi_other","lecanoromycetes",
        "insects","amphibians","stylommatophora")

def partitions(region):
    import h3
    w,e,s,n=REGIONS[region]
    poly=h3.LatLngPoly([(s-.5,w-.5),(s-.5,e+.5),(n+.5,e+.5),(n+.5,w-.5)])
    fine=h3.h3shape_to_cells_experimental(poly,4,"overlap")
    ids=sorted({h3.str_to_int(h3.cell_to_parent(x,0)) for x in fine})
    for y in np.arange(s,n+.01,.25):
        for x in np.arange(w,e+.01,.25):
            if h3.str_to_int(h3.cell_to_parent(h3.latlng_to_cell(y,x,10),0)) not in ids:
                raise ValueError("partition coverage")
    if not ids or len(ids)>12:raise ValueError("unexpected root count")
    return [f"{ROOT}/h0={i}/data_0.parquet" for i in ids]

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
      WHERE upper(occurrencestatus)='PRESENT' AND upper(basisofrecord)='HUMAN_OBSERVATION'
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

def run(station_csv,region,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    sites=pd.read_csv(station_csv,dtype={"station":str})
    if sites.station.duplicated().any():raise ValueError("station keys")
    def finish(r):
        r.update(region=region,snapshot=SNAPSHOT,
            warning="Selected station catchments; 2021–24 four/day historical fog label rate, not true organism exposure. 2019–25 GBIF observer-day record composition, not occupancy. Spatially independent split is within region, not independent dataset. No species confirmation or p-values.")
        (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
        print("GLOBAL_BIO "+json.dumps(r,allow_nan=False),flush=True)
    if len(sites)<12 or sites.fog.notna().sum()<12:
        finish(dict(status="blocked_weather_support",planned=len(sites),supported=int(sites.fog.notna().sum())));return
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp);s=session()
        ch=climate(s,p);eh=acquire_dem(s,p)
        sites=station_split(sites)
        for n,k in (("temperature",1),("precipitation",12)):
            sites[n]=sample(p/f"wc2.1_5m_bio_{k}.tif",sites)
        sites["usable"]=sites.buffer_ok&sites.years_supported.ge(3)&np.isfinite(sites[CONTROLS+["fog"]]).all(axis=1)&sites.temperature.between(-90,65)&sites.precipitation.between(0,20000)
        dem=local_dem(sites,p)
    usable=sites[sites.usable].copy()
    base=dict(planned=len(sites),supported=int(sites.fog.notna().sum()),usable=len(usable),
        usable_split={str(k):int(v) for k,v in usable.split.value_counts().items()},
        worldclim_sha256=ch,elevation_sha256=eh)
    print("GLOBAL_BIO_INPUT "+json.dumps(dict(region=region,**base),allow_nan=False),flush=True)
    if len(usable)<12:
        finish(dict(base,status="blocked_buffered_weather_support"));return
    urls=partitions(region);c=connect()
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"],hive_partitioning=true)"
    schema=set(c.execute("DESCRIBE SELECT * FROM "+rel).fetchdf().column_name)
    if not {"phylum","class","order","specieskey","recordedby","gbifid","coordinateuncertaintyinmeters"}<=schema:
        raise ValueError("snapshot schema")
    meta=c.execute("SELECT num_rows FROM parquet_file_metadata(["+",".join("'"+u+"'" for u in urls)+"])").fetchdf()
    base.update(partitions=len(urls),partition_rows=int(meta.num_rows.sum()))
    print("GLOBAL_BIO_PARTITIONS "+json.dumps(dict(region=region,**base),allow_nan=False),flush=True)
    c.register("station_table",sites[["station","lat","lon","elevation","usable"]])
    c.register("dem_table",dem)
    start=time.monotonic();g=fetch(c,rel,region);c.close()
    print("GLOBAL_BIO_JOIN "+json.dumps(dict(region=region,rows=len(g),species=int(g.sp.nunique()),elapsed_s=round(time.monotonic()-start,1))),flush=True)
    names=g.groupby("sp").species.agg(lambda x:sorted(set(x))[0]).to_dict()
    all_results=[];all_species=[];summaries=[]
    for weight,label in (("obs5","primary_observer_day_5km"),("raw5","raw_5km"),("obs10","observer_day_10km")):
        q=g[g[weight]>0].copy()
        q["panel_id"]=q[["dataset","grp"]].astype(str).agg("|".join,axis=1)
        q=q.rename(columns={weight:"n"})
        q=q.groupby(["panel_id","station","sp"],as_index=False).n.sum()
        if len(q):
            r,sp=run_panels(q,usable[usable.station.isin(q.station)].copy())
        else:r=sp=pd.DataFrame()
        r["analysis"]=label;sp["analysis"]=label
        if "sp" in sp:sp["species_name"]=sp.sp.map(names)
        all_results.append(r);all_species.append(sp)
        groups={}
        for grp in GROUPS:
            sub=g[g.grp.eq(grp)&g[weight].gt(0)]
            v=r[r.panel_id.str.endswith("|"+grp)] if "panel_id" in r else r
            w=sp[sp.panel_id.str.endswith("|"+grp)] if "panel_id" in sp else sp
            groups[grp]=dict(counts=int(sub[weight].sum()),species=int(sub.sp.nunique()),stations=int(sub.station.nunique()),
                panels=len(v),tested=int(v.get("status",pd.Series(dtype=str)).eq("tested").sum()),
                positive_community=int(v.get("community_increment",pd.Series(dtype=bool)).eq(True).sum()),
                relative_share_signals=int(w.get("concordant_exploratory_share_signal",pd.Series(dtype=bool)).eq(True).sum()))
        rep=dict(analysis=label,groups=groups,panels=len(r),
            tested=int(r.get("status",pd.Series(dtype=str)).eq("tested").sum()),
            positive_community=int(r.get("community_increment",pd.Series(dtype=bool)).eq(True).sum()),
            relative_share_signals=int(sp.get("concordant_exploratory_share_signal",pd.Series(dtype=bool)).eq(True).sum()),
            blocked=r.loc[r.status.eq("blocked"),"reason"].value_counts().to_dict() if "status" in r else {})
        summaries.append(rep);print("GLOBAL_BIO_MODEL "+json.dumps(dict(region=region,**rep),allow_nan=False),flush=True)
    pd.concat(all_results,ignore_index=True).to_csv(out/"community_panels.csv",index=False)
    pd.concat(all_species,ignore_index=True).to_csv(out/"relative_share_contrasts.csv",index=False)
    finish(dict(base,status="regional_record_composition_pilot",matched_species=int(g.sp.nunique()),
        matched_datasets=int(g.dataset.nunique()),analyses=summaries))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--region",required=True,choices=REGIONS);p.add_argument("--out",required=True);a=p.parse_args()
    run(a.stations,a.region,a.out)
