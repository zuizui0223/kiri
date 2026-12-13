"""V0.31: GHCNh migration audit, not an exposure validation.

Freeze an outcome-blind 2024 overlap pilot from the existing source frame.
Discover actual schema, source IDs, report types, QC and visibility units.
Do not assign new fog labels until source-format equivalence is established.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib,re
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from scripts.satellite_station_panel import inventory
from scripts.fresh_global_calendar import blocks,zones

BASE="https://noaa-ghcnh-pds.s3.amazonaws.com"
META="hourly/doc/ghcnh-station-list.csv"
TIME=["Year","Month","Day","Hour","Minute"]
VARS=["visibility","pres_wx_MW1","pres_wx_MW2","pres_wx_MW3",
      "pres_wx_AW1","pres_wx_AW2","pres_wx_AW3",
      "pres_wx_AU1","pres_wx_AU2","pres_wx_AU3"]
SUFFIXES=["","_Measurement_Code","_Quality_Code","_Report_Type","_Source_Code","_Source_Station_ID"]

def normalize_id(v):
    s=str(v).strip()
    # Accept only an explicitly identifiable ISD USAF/WBAN identifier.
    return s.replace("-","") if re.fullmatch(r"\d{6}-?\d{5}",s) else None

def map_sites(a,m):
    req={"GHCN_ID","LATITUDE","LONGITUDE","ELEVATION"}
    if not req<=set(m):raise ValueError("unexpected station list schema")
    m=m.copy()
    for k in GEO:m[k]=pd.to_numeric(m[k],errors="coerce")
    m=m[m.GHCN_ID.str.fullmatch(r"[A-Za-z0-9]{11}",na=False)&np.isfinite(m[GEO].to_numpy(float)).all(axis=1)]
    if m.GHCN_ID.duplicated().any():
        g=m.groupby("GHCN_ID")[GEO].nunique()
        bad=set(g[g.gt(1).any(axis=1)].index)
        m=m[~m.GHCN_ID.isin(bad)].drop_duplicates("GHCN_ID")
    rows=[]
    for r in a.to_dict("records"):
        ok=(m.LATITUDE-r["LATITUDE"]).abs().le(.001)&((m.LONGITUDE-r["LONGITUDE"]+180)%360-180).abs().le(.001)&(m.ELEVATION-r["ELEVATION"]).abs().le(10)
        q=m[ok]
        rows.append(dict(**r,metadata_matches=len(q),GHCN_ID=q.GHCN_ID.iloc[0] if len(q)==1 else None))
    return pd.DataFrame(rows)

def pilot(a):
    q=a[a.metadata_matches.eq(1)].copy()
    q=q[~q.GHCN_ID.duplicated(keep=False)].copy()
    q["zone"]=zones(q.LONGITUDE,q.LATITUDE)
    q["block"]=blocks(q.LONGITUDE,q.LATITUDE)
    q["high"]=q.ELEVATION.ge(1500)
    q["rank"]=q.STATION.map(lambda x:hashlib.sha256(("kiri-v031-bridge:"+x).encode()).hexdigest())
    # Fixed pilot: first up to 12 distinct-zone high stations; up to
    # 12 other distinct-zone stations; no weather- or fog-based selection.
    q=q.sort_values("rank")
    return pd.concat([q[q.high].drop_duplicates("zone").head(12),
                      q[~q.high].drop_duplicates("zone").head(12)],ignore_index=True)

def fetch(sid,gid,year):
    path=f"hourly/access/by-year/{year}/psv/GHCNh_{gid}_{year}.psv"
    with gv.session() as s:r=gv.get(s,BASE+"/"+path)
    keep=set(TIME+GEO+["Station_ID","STATION","Station_name","Latitude","Longitude","Elevation"]+[v+s for v in VARS for s in SUFFIXES])
    d=pd.read_csv(io.BytesIO(r.content),sep="|",dtype=str,keep_default_na=False,usecols=lambda c:c in keep,low_memory=False)
    d.columns=d.columns.str.strip()
    rename={"Latitude":"LATITUDE","Longitude":"LONGITUDE","Elevation":"ELEVATION"}
    if set(rename)&set(d):d=d.rename(columns=rename)
    if not set(TIME+GEO+["visibility"])<=set(d):raise ValueError("station-year schema")
    if d.columns.duplicated().any():raise ValueError("duplicate column")
    # Retain the original strings; no inference about QC meaning or units.
    t=pd.to_datetime(dict(year=pd.to_numeric(d.Year,errors="coerce"),month=pd.to_numeric(d.Month,errors="coerce"),
        day=pd.to_numeric(d.Day,errors="coerce"),hour=pd.to_numeric(d.Hour,errors="coerce"),
        minute=pd.to_numeric(d.Minute,errors="coerce")),utc=True,errors="coerce")
    d["time"]=t
    d["ISD_STATION"]=sid;d["GHCN_ID"]=gid;d["archive_year"]=year
    return d

def legacy_visibility(sid,old):
    # Original routine report decoder and exact timestamp/geometry replay.
    gv.YEAR=2024
    q,_=gv.process((f"2024/{sid}.csv","bridge"))
    z=old[KEYS+["time","fog"]+GEO].merge(q[KEYS+["time","fog","visibility_m","REPORT_TYPE"]+GEO],
        on=KEYS,how="left",validate="one_to_one",suffixes=("","_isd"),indicator=True)
    if not z._merge.eq("both").all() or not z.time.eq(z.time_isd).all():
        raise ValueError("legacy report timestamp mismatch")
    for k in GEO+["fog"]:
        if not np.allclose(z[k],z[k+"_isd"],rtol=0,atol=1e-10,equal_nan=True):
            raise ValueError("legacy report replay "+k)
    return z[["time","visibility_m","REPORT_TYPE"]]

def visibility_bridge(a,r,old):
    needed=["visibility"+s for s in ("","_Source_Station_ID","_Report_Type","_Quality_Code")]
    if not set(needed)<=set(a):return {"status":"missing_fields"}
    q=a[a.visibility_Source_Station_ID.map(normalize_id).eq(r["STATION"])&a.visibility.ne("")].copy()
    q["value"]=pd.to_numeric(q.visibility,errors="coerce")
    q=q.dropna(subset=["value"])
    # Ambiguous duplicate values at a time are not arbitrarily selected.
    z=q.groupby("time").value.agg(["nunique","first"])
    z=z[z["nunique"].eq(1)].reset_index().rename(columns={"first":"new_raw_visibility"})
    o=legacy_visibility(r["STATION"],old)
    j=o.merge(z[["time","new_raw_visibility"]],on="time",how="inner",validate="one_to_one").dropna(subset=["visibility_m"])
    info=dict(status="numeric_unit_diagnostic",pairs=len(j))
    if len(j):
        for k,f in [("raw_as_m",1.),("raw_as_km",1000.)]:
            e=j.new_raw_visibility*f-j.visibility_m
            info[k]=dict(exact=int(e.abs().le(1e-6).sum()),within_10m=int(e.abs().le(10.).sum()),
                median_abs_error_m=float(e.abs().median()))
    return info

def inspect(d,r,old):
    y=int(d.archive_year.iloc[0]);t=d.time
    q=d[t.notna()&t.dt.year.eq(y)].copy()
    g=q[GEO].apply(pd.to_numeric,errors="coerce")
    geom=(g.LATITUDE-r["LATITUDE"]).abs().le(.001)&((g.LONGITUDE-r["LONGITUDE"]+180)%360-180).abs().le(.001)&(g.ELEVATION-r["ELEVATION"]).abs().le(10)
    a=q[geom].copy()
    info=dict(year=y,rows=len(d),year_rows=len(q),geometry_rows=len(a),
        months=sorted(int(x) for x in q.time.dt.month.unique()),
        columns=sorted(set(d.columns)),variables={})
    for v in VARS:
        if v not in a:continue
        x=a[a[v].ne("")].copy()
        rec=dict(nonblank=len(x),exact_isd_source=0)
        for suffix in SUFFIXES[1:]:
            k=v+suffix
            if k in x:
                if suffix=="_Source_Station_ID":
                    rec["exact_isd_source"]=int(x[k].map(normalize_id).eq(r["STATION"]).sum())
                    rec["source_id_examples"]=x[k].value_counts().head(5).to_dict()
                else:rec[suffix.lstrip("_")]=x[k].value_counts().head(20).to_dict()
        info["variables"][v]=rec
    if y==2024:
        vis="visibility_Source_Station_ID"
        eligible=a[a[vis].map(normalize_id).eq(r["STATION"])] if vis in a else a.iloc[:0]
        info["old_rows"]=len(old)
        info["old_known_fog"]=int(old.fog.sum())
        info["exact_time_geometry_rows"]=int(old.time.isin(a.time).sum())
        info["exact_time_visibility_source_rows"]=int(old.time.isin(eligible.loc[eligible.visibility.ne(""),"time"]).sum())
        try:info["visibility_bridge"]=visibility_bridge(a,r,old)
        except Exception as e:info["visibility_bridge"]=dict(status="blocked",error=repr(e))
    return info

def run(source,previous,out):
    source,previous,out=map(pathlib.Path,(source,previous,out));out.mkdir(parents=True,exist_ok=True)
    old=json.loads((previous/"summary.json").read_text())
    if old["status"]!="fixed_2025_mountain_reference_plan" or old["metadata_full_year"]!=0 or old["gate"]:raise ValueError("V0.30 identity")
    a=read(source/"source_rows.csv.gz")
    if (len(a),a.STATION.nunique())!=(16266,425):raise ValueError("source identity")
    # Geometry must be fixed over source rows; do not collapse moving stations.
    fixed=a.groupby("STATION")[GEO].nunique().eq(1).all(axis=1)
    s=a[a.STATION.isin(fixed[fixed].index)][["STATION"]+GEO].drop_duplicates()
    with gv.session() as session:
        h=pd.read_csv(io.StringIO(gv.get(session,gv.HISTORY).text),dtype=str)
        inv=inventory(session,2025)
        h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
        hist=h[h.id.isin(inv)].copy()
        end=pd.to_numeric(hist.END,errors="coerce")
        r=dict(status="ghcnh_migration_audit",legacy_2025_inventory=len(inv),
            legacy_metadata_rows=len(hist),legacy_max_end=int(end.max()) if end.notna().any() else None,
            legacy_end_ge20251231=int(end.ge(20251231).sum()),
            legacy_end_counts={str(k):int(v) for k,v in end.value_counts().head(10).items()},
            fixed_source_sites=len(s),metadata_url=BASE+"/"+META,pilot={},warning="Schema and source identity pilot only. No GHCNh fog classification, training, or mountain validation. Do not infer QC equivalence from similar column names.")
        print(json.dumps({k:v for k,v in r.items() if k!="pilot"}),flush=True)
        try:
            raw=gv.get(session,BASE+"/"+META).content
            (out/"station_list.csv").write_bytes(raw)
            meta=pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False)
            meta.columns=meta.columns.str.strip()
        except Exception as e:
            r["metadata_error"]=repr(e)
            (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r));return
    r["ghcnh_metadata_rows"]=len(meta);r["ghcnh_metadata_columns"]=list(meta.columns)
    try:m=map_sites(s,meta)
    except ValueError as e:
        r["metadata_error"]=str(e);(out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r));return
    m.to_csv(out/"station_crosswalk_candidates.csv",index=False)
    p=pilot(m)
    p.to_csv(out/"pilot_plan.csv",index=False)
    r.update(unique_geometry_candidates=int(m.metadata_matches.eq(1).sum()),
        ambiguous_geometry_candidates=int(m.metadata_matches.gt(1).sum()),pilot_sites=len(p),pilot_high1500=int(p.high.sum()))
    print(json.dumps({k:v for k,v in r.items() if k!="pilot"}),flush=True)
    if len(p):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            jobs={ex.submit(fetch,x["STATION"],x["GHCN_ID"],y):(x,y) for x in p.to_dict("records") for y in (2024,2025)}
            for f in concurrent.futures.as_completed(jobs):
                x,y=jobs[f];sid=x["STATION"];gid=x["GHCN_ID"]
                key=f"{sid}:{y}"
                try:
                    d=f.result()
                    info=inspect(d,x,a[a.STATION.eq(sid)])
                    info.update(status="ok",STATION=sid,GHCN_ID=gid)
                    d.to_csv(out/f"pilot_{sid}_{y}.csv.gz",index=False)
                except Exception as e:info=dict(status="failed",STATION=sid,GHCN_ID=gid,year=y,error=repr(e))
                r["pilot"][key]=info;print(json.dumps(info,allow_nan=False),flush=True)
    r["successful_files"]=sum(x["status"]=="ok" for x in r["pilot"].values())
    r["exact_time_visibility_source_rows_2024"]=sum(x.get("exact_time_visibility_source_rows",0) for x in r["pilot"].values())
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in r.items() if k!="pilot"},allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","previous","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
