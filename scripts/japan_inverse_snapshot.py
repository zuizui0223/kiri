"""Pinned public H3 GBIF snapshot. Aggregate inside runner; never export locations."""
import argparse,json,pathlib,time
import numpy as np
import pandas as pd
from kiri.japan_inverse_support import W,E,S,N,CONTROLS
from kiri.inverse_sdm_composition import screen_counts

SNAPSHOT="2026-09"
ENDPOINT="s3-west.nrp-nautilus.io"
ROOT=f"s3://public-gbif/{SNAPSHOT}/hex"
NEEDED={"gbifid","datasetkey","countrycode","specieskey","species","kingdom","class",
    "order","basisofrecord","year","month","day","recordedby","occurrencestatus",
    "decimallatitude","decimallongitude","coordinateuncertaintyinmeters","establishmentmeans","issue"}

def plan():
    import h3
    # Deliberately overcover the rectangle; fine cells + padded margins account
    # for H3 logical-parent vs point-in-coarse-cell boundary differences.
    poly=h3.LatLngPoly([(S-1,W-1),(S-1,E+1),(N+1,E+1),(N+1,W-1)])
    fine=h3.h3shape_to_cells_experimental(poly,4,"overlap")
    coarse=sorted({h3.str_to_int(h3.cell_to_parent(c,0)) for c in fine})
    # Ensure every sample of the exact bounding rectangle maps to included roots.
    for y in np.arange(S,N+.01,.25):
        for x in np.arange(W,E+.01,.25):
            if h3.str_to_int(h3.cell_to_parent(h3.latlng_to_cell(y,x,10),0)) not in coarse:
                raise ValueError("snapshot partition support")
    if not coarse or len(coarse)>12:raise ValueError("unexpected root partition plan")
    return [f"{ROOT}/h0={c}/data_0.parquet" for c in coarse]

def connect():
    import duckdb
    c=duckdb.connect()
    c.execute("INSTALL httpfs; LOAD httpfs;")
    c.execute("SET s3_endpoint = '"+ENDPOINT+"'; SET s3_url_style = 'path'; SET s3_region='us-west-2';")
    c.execute("SET threads=2; SET memory_limit='4GB'; SET http_timeout=120;")
    return c

def relation(c,urls):
    # Paths are generated solely from fixed snapshot and H3 integer IDs.
    rel="read_parquet(["+",".join("'"+u+"'" for u in urls)+"], hive_partitioning=true)"
    schema=c.execute("DESCRIBE SELECT * FROM "+rel).fetchdf()
    if not NEEDED<=set(schema.column_name):raise ValueError("missing snapshot fields: "+str(NEEDED-set(schema.column_name)))
    return rel,schema

def audit(out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    urls=plan();c=connect()
    rel,schema=relation(c,urls)
    # Footer-only metadata count, no occurrence download.
    meta=c.execute("SELECT file_name, num_rows, num_row_groups FROM parquet_file_metadata(["+
        ",".join("'"+u+"'" for u in urls)+"])").fetchdf()
    report=dict(status="snapshot_schema_audited",snapshot=SNAPSHOT,source="GBIF AWS 2026-09-01 via Source Cooperative",
        endpoint=ENDPOINT,partitions=urls,files=meta.to_dict("records"),
        schema=schema[["column_name","column_type"]].to_dict("records"))
    (out/"snapshot_plan.json").write_text(json.dumps(report,indent=2,default=str))
    print("SNAPSHOT_SUMMARY "+json.dumps(dict(status=report["status"],partitions=len(urls),
        partition_rows=int(meta.num_rows.sum()),fields=len(schema)),allow_nan=False),flush=True)
    c.close()

def fetch_counts(c,rel):
    sql=f"""
    WITH candidate AS (
       SELECT CAST(gbifid AS VARCHAR) AS id, CAST(datasetkey AS VARCHAR) AS dataset,
          CAST(specieskey AS VARCHAR) AS sp, CAST(species AS VARCHAR) AS species,
          CASE WHEN upper(kingdom)='PLANTAE' THEN 'plants'
               WHEN upper(kingdom)='FUNGI' THEN 'fungi'
               WHEN upper("class")='INSECTA' THEN 'insects'
               WHEN upper("class")='AMPHIBIA' THEN 'amphibians' END AS grp,
          coalesce(nullif(trim(CAST("order" AS VARCHAR)),''),'unknown') AS taxorder,
          decimallongitude AS lon, decimallatitude AS lat,
          coordinateuncertaintyinmeters AS u,
          nullif(trim(CAST(recordedby AS VARCHAR)),'') AS observer,
          try_cast(year AS INTEGER) AS yy,try_cast(month AS INTEGER) AS mm,try_cast(day AS INTEGER) AS dd
       FROM {rel}
       WHERE countrycode='JP' AND upper(occurrencestatus)='PRESENT'
         AND upper(basisofrecord)='HUMAN_OBSERVATION'
         AND try_cast(year AS INTEGER) BETWEEN 2019 AND 2025
         AND decimallongitude>={W} AND decimallongitude<{E}
         AND decimallatitude>={S} AND decimallatitude<{N}
         AND coordinateuncertaintyinmeters>0 AND coordinateuncertaintyinmeters<=500
         AND specieskey IS NOT NULL AND species IS NOT NULL AND datasetkey IS NOT NULL
         AND (upper(kingdom) IN ('PLANTAE','FUNGI') OR upper("class") IN ('INSECTA','AMPHIBIA'))
         AND NOT regexp_matches(upper(coalesce(CAST(issue AS VARCHAR),'')),
              'COORDINATE_INVALID|COORDINATE_OUT_OF_RANGE|ZERO_COORDINATE|COUNTRY_COORDINATE_MISMATCH|COORDINATE_REPROJECTION_FAILED')
         AND NOT regexp_matches(upper(coalesce(CAST(establishmentmeans AS VARCHAR),'')),'CULTIVATED|CAPTIVE|MANAGED')
    ), cell AS (
       SELECT *,CAST(floor(lon*12) AS INTEGER) AS ix, CAST(floor(lat*12) AS INTEGER) AS iy
       FROM candidate WHERE grp IS NOT NULL AND id IS NOT NULL
    ), valid AS (
       SELECT *, CAST(ix AS VARCHAR)||':'||CAST(iy AS VARCHAR) AS cell_id
       FROM cell
       WHERE least(lon-ix/12.0,(ix+1)/12.0-lon)*110000*cos(radians(greatest(abs(iy/12.0),abs((iy+1)/12.0))))>=u
         AND least(lat-iy/12.0,(iy+1)/12.0-lat)*110000>=u
    )
    SELECT dataset,grp,taxorder,sp,species,cell_id,
        count(DISTINCT id) AS raw_count,
        count(DISTINCT (observer,yy,mm,dd)) FILTER
          (WHERE observer IS NOT NULL AND try_cast(printf('%04d-%02d-%02d',yy,mm,dd) AS DATE) IS NOT NULL) AS observer_day_count
    FROM valid GROUP BY ALL
    """
    return c.execute(sql).fetchdf()

def summarize(r):
    if not len(r):return dict(attempted=0,tested=0,signals=0,blocked={})
    return dict(attempted=len(r),tested=int(r.status.eq("tested").sum()),
        signals=int(r.get("replicated_composition_signal",pd.Series(False,index=r.index)).eq(True).sum()),
        blocked=r.loc[r.status.eq("blocked"),"reason"].value_counts().to_dict() if "reason" in r else {})

def analyze(env,planfile,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(pathlib.Path(planfile).read_text())
    urls=manifest["partitions"]
    if manifest["snapshot"]!=SNAPSHOT or urls!=plan():raise ValueError("plan mismatch")
    cells=pd.read_csv(env,dtype={k:str for k in ("cell_id","region","block","split","native_id")})
    cells=cells[cells.coverage.ge(.8)&np.isfinite(cells[CONTROLS+["fog"]]).all(axis=1)].copy()
    if not len(cells):raise ValueError("no supported near-surface cells")
    c=connect();rel,_=relation(c,urls);start=time.monotonic()
    g=fetch_counts(c,rel);c.close()
    if g.empty:raise ValueError("snapshot query returned zero records; audit schema/filter")
    print("COUNT_SUMMARY "+json.dumps(dict(aggregate_rows=len(g),records=int(g.raw_count.sum()),
        species=int(g.sp.nunique()),elapsed_seconds=round(time.monotonic()-start,1)),allow_nan=False),flush=True)
    raw_counts=g.copy()
    g=g[g.cell_id.isin(cells.cell_id)].copy()
    names=g.groupby("sp").species.agg(lambda x:sorted(set(x))[0]).to_dict()
    all_results=[];reports=[]
    for groupby,weight,label in [
        (["dataset","grp"],"raw_count","raw_broad"),
        (["dataset","grp"],"observer_day_count","observer_day_broad"),
        (["dataset","grp","taxorder"],"observer_day_count","observer_day_order")]:
        q=g[g[weight]>0].copy()
        q["panel_id"]=q[groupby].astype(str).agg("|".join,axis=1)
        q=q.rename(columns={"sp":"species_id",weight:"record_count"})
        q=q.groupby(["panel_id","species_id","cell_id"],as_index=False).record_count.sum()
        # Counts may include repeated individuals; never use as absolute abundance.
        r=screen_counts(q,cells,CONTROLS,"proxy")
        r["analysis"]=label
        r["species_name"]=r.species_id.map(names)
        all_results.append(r)
        rep=dict(analysis=label,counts=int(q.record_count.sum()),species=int(q.species_id.nunique()),
            panels=int(q.panel_id.nunique()),species_panel_cells=len(q),**summarize(r))
        reports.append(rep)
        print("MODEL_SUMMARY "+json.dumps(rep,allow_nan=False),flush=True)
    results=pd.concat(all_results,ignore_index=True)
    results.to_csv(out/"species_composition_proxy.csv",index=False)
    # Broad raw vs observer-day agreement in the same dataset/group panel.
    if len(results) and "replicated_composition_signal" in results:
        selected=results[results.replicated_composition_signal.eq(True)]
        a=selected[selected.analysis.eq("raw_broad")][["panel_id","species_id","direction"]]
        b=selected[selected.analysis.eq("observer_day_broad")][["panel_id","species_id","direction"]]
        overlap=a.merge(b,on=["panel_id","species_id","direction"])
        n_agree=len(overlap);n_agree_species=overlap.species_id.nunique()
    else:n_agree=n_agree_species=0
    report=dict(status="real_japan_record_composition_proxy_only",snapshot=SNAPSHOT,
        all_query_records=int(raw_counts.raw_count.sum()),all_query_species=int(raw_counts.sp.nunique()),
        joined_records=int(g.raw_count.sum()),joined_species=int(g.sp.nunique()),
        joined_cells=int(g.cell_id.nunique()),joined_observer_day_species_cell_counts=int(g.observer_day_count.sum()),
        supported_environment_cells=len(cells),models=reports,
        concordant_raw_observer_day_panel_signals=int(n_agree),concordant_species=int(n_agree_species),
        warning="Conditional record composition, not occupancy or fog adaptation. Observer-day proxy, not complete sampling events. 2024 sparse ERA5 liquid proxy matched to 2019–25 records. No PA validation, no p/q. Country=JP inside archived 125–146E 24–46N only. No raw coordinates or cell-level biological data exported.")
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("JAPAN_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--audit",action="store_true");p.add_argument("--env");p.add_argument("--plan");p.add_argument("--out",required=True)
    a=p.parse_args()
    if a.audit:audit(a.out)
    elif a.env and a.plan:analyze(a.env,a.plan,a.out)
    else:p.error("audit or env+plan required")
