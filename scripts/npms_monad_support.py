"""Separate 1-km monad support audit, not a relaxation of point precision.
No raw coordinates, sample/plot IDs or species-location data are exported.
"""
import argparse,io,json,pathlib,re,tempfile,zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from kiri.splot_station_support import xyz,R
from scripts.uk_monitoring_fog import acquire_tables,bng_corner,get_weather,metric_counts
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session

def monad_corner(x):
    e,n,size=bng_corner(x)
    if size==1000:return e,n
    # Documented OSGB monad, alternate explicit metric corner representation.
    m=re.fullmatch(r"\s*(\d{1,6})\s*[,; /]\s*(\d{1,7})\s*",str(x))
    if m:
        e,n=map(int,m.groups())
        if 0<=e<700000 and 0<=n<1300000 and e%1000==0 and n%1000==0:return float(e),float(n)
    return np.nan,np.nan

def format_class(x):
    if pd.isna(x):return "missing"
    q=str(x).strip()
    if re.fullmatch(r"[A-Za-z]{2}\s*[\d\s]+",q):return "letter_gridref"
    if re.fullmatch(r"[-+\d.,; /]+",q):return "numeric"
    return "other"

def metadata_tables(root):
    with zipfile.ZipFile(root/"npms.zip") as z:
        name=[x for x in z.namelist() if x.endswith(".docx")]
        if len(name)!=1:raise ValueError("metadata member")
        with zipfile.ZipFile(io.BytesIO(z.read(name[0]))) as a:
            e=ET.fromstring(a.read("word/document.xml"))
    tables=[]
    for t in e.findall(".//{*}tbl"):
        rows=[]
        for tr in t.findall("./{*}tr"):
            rows.append([" ".join(v.text or "" for v in c.findall(".//{*}t")).strip() for c in tr.findall("./{*}tc")])
        flat=" ".join(" ".join(r) for r in rows)
        if re.search(r"inventory|wildflower|record.status|survey.id|verified|considered.correct",flat,re.I):
            tables.append(rows)
    codes=set()
    for t in tables:
        for row in t:
            codes.update(re.findall(r"\b(\d+)\s*=\s*Inventory\s+survey\b"," ".join(row),re.I))
            if re.search(r"\binventory\b"," ".join(row),re.I):
                for c in row:
                    if c.strip() in {"87","154","155"}:codes.add(c.strip())
    return tables,next(iter(codes)) if len(codes)==1 else None

def geometry(samples,stations,root,radius):
    q=samples.copy()
    if q.empty:return q.assign(reason=pd.Series(dtype=str),station=pd.Series(dtype=str))
    tr=Transformer.from_crs(27700,4326,always_xy=True)
    q["lon"],q["lat"]=tr.transform(q.east.to_numpy()+500,q.north.to_numpy()+500)
    center=xyz(q.lat,q.lon)
    corners=[]
    for dx,dy in ((0,0),(0,1000),(1000,0),(1000,1000)):
        lon,lat=tr.transform(q.east.to_numpy()+dx,q.north.to_numpy()+dy)
        a=xyz(lat,lon);d=2*R*np.arcsin(np.minimum(1,np.linalg.norm(a-center,axis=1)/2))
        corners.append(d)
    bound=np.max(np.stack(corners),axis=0)+20
    dist,ix=cKDTree(xyz(stations.lat,stations.lon)).query(center,k=2)
    m=2*R*np.arcsin(np.minimum(1,dist/2))
    q["station"]=stations.station.to_numpy()[ix[:,0]]
    q["distance_m"]=m[:,0]
    q["bound_m"]=bound
    # Sample the coarse DEM at the monad centre. Not a measured plot altitude.
    elev=sample(root/"wc2.1_5m_elev.tif",q)
    e=stations.elevation.to_numpy()[ix[:,0]]
    weather=stations.complete_weather.to_numpy()[ix[:,0]]
    q["reason"]=np.select([m[:,0]+bound>radius,m[:,1]-m[:,0]<=2*bound,
        ~np.isfinite(elev)|~pd.Series(elev).between(-100,5000).to_numpy(),
        abs(elev-e)>100,~weather],["whole_monad_outside_radius","ambiguous_whole_monad",
        "missing_elevation","terrain_mismatch","weather_incomplete"],default="")
    return q

def run(stationpath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=get_weather(stationpath)
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);t,manifest=acquire_tables("npms",root);tables,inventory=metadata_tables(root)
        s=t["sampleinfowithlatlong_2015to2025.csv"];o=t["occurrences_2015to2025.csv"];a=t["sampleattributes_2015to2025.csv"];d=t["dominscores.csv"];l=t["locations_2015to2025.csv"]
        if (len(s),len(o),len(a),len(l))!=(27611,271701,293561,5360):raise ValueError("denominator")
        if s.id.isna().any() or s.id.duplicated().any():raise ValueError("duplicate/missing sample keys")
        # Exact copies can be deduplicated; if a source occurrence ID maps to
        # conflicting records, exclude every row for that ID and audit loss.
        occurrence_rows_original=len(o)
        missing_occurrence_id=int(o.id.isna().sum())
        o=o[o.id.notna()].copy()
        before=len(o);o=o.drop_duplicates()
        exact_copies=before-len(o)
        conflicts=o.id.duplicated(keep=False)
        conflict_rows=int(conflicts.sum())
        conflict_ids=int(o.loc[conflicts,"id"].nunique())
        o=o[~conflicts].copy()
        key_audit=dict(original_rows=occurrence_rows_original,missing_id_rows=missing_occurrence_id,
            exact_duplicate_rows=exact_copies,conflicting_id_rows=conflict_rows,
            conflicting_ids=conflict_ids,retained_rows=len(o))
        print("NPMS_OCCURRENCE_KEYS "+json.dumps(key_audit),flush=True)
        if o.id.duplicated().any():raise ValueError("occurrence dedup failed")
        s["year"]=pd.to_datetime(s.date_start,errors="coerce",dayfirst=True,format="mixed").dt.year
        recent=s[s.year.between(2021,2024)].copy()
        if len(recent)!=8938:raise ValueError("recent denominator")
        r=dict(status="monad_geometry_and_protocol_support_only",source=manifest,metadata_tables=tables,
            inventory_survey_id=inventory,recent_samples=len(recent),occurrence_key_audit=key_audit,
            entered_sref_system_counts=metric_counts(recent.entered_sref_system),
            entered_sref_format_counts=metric_counts(recent.entered_sref.map(format_class)),
            monad_format_counts=metric_counts(recent.monad.map(format_class)),
            monad_crs_counts=metric_counts(recent.monadCRS),country_counts=metric_counts(recent.country))
        q=recent[recent.monadCRS.str.upper().eq("OSGB")&recent.country.eq("Britain")].copy()
        axy=np.array([monad_corner(x) for x in q.monad],float).reshape(-1,2)
        q["east"]=axy[:,0];q["north"]=axy[:,1];q=q[np.isfinite(q[["east","north"]]).all(axis=1)].copy()
        r.update(parsed_monad_samples=len(q))
        lon=pd.to_numeric(q.LONGITUDE,errors="coerce");lat=pd.to_numeric(q.LATITUDE,errors="coerce")
        x,y=Transformer.from_crs(4326,27700,always_xy=True).transform(lon.to_numpy(),lat.to_numpy())
        q=q[(x>=q.east-10)&(x<=q.east+1010)&(y>=q.north-10)&(y<=q.north+1010)&q.location_id.isin(l.location_id)].copy()
        r["coordinate_consistent_monad_samples"]=len(q)
        print("NPMS_MONAD_SCHEMA "+json.dumps({k:v for k,v in r.items() if k!="source"},allow_nan=False),flush=True)
        h=acquire_dem(session(),root)
        if h!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
        dom=d[["domin","dominIndex","midPoint"]].dropna(subset=["domin"]).copy()
        bad=dom[dom.duplicated("domin",keep=False)]
        dom=dom[~dom.domin.isin(bad.domin)]
        rows=[]
        for radius in (5,10):
            m=geometry(q,w,root,radius*1000);b=m[m.reason.eq("")]
            z=o[o.sample_id.isin(b.id)]
            inv=b[b.survey_id.eq(inventory)] if inventory else b.iloc[:0]
            zz=o[o.sample_id.isin(inv.id)]
            rep=dict(radius_km=radius,weather_matched_samples=len(b),locations=int(b.location_id.nunique()),
                monads=int(b.monad.nunique()),stations=int(b.station.nunique()),occurrence_rows=len(z),taxa=int(z.taxonversionkey.nunique()),
                survey_id_counts=metric_counts(b.survey_id),inventory_samples=len(inv),
                inventory_locations=int(inv.location_id.nunique()),inventory_stations=int(inv.station.nunique()),
                inventory_occurrences=len(zz),inventory_taxa=int(zz.taxonversionkey.nunique()),
                inventory_domin_mapped=int(zz.domin.isin(dom.domin).sum()),
                blocked=metric_counts(m.loc[m.reason.ne(""),"reason"]))
            rows.append(rep);print("NPMS_MONAD_SUPPORT "+json.dumps(rep,allow_nan=False),flush=True)
        r["analyses"]=rows
    r["warning"]="Distinct whole-1km-cell containment audit, not point precision or a relaxed PA screen. Actual plot locations and microclimate not inferred. Coarse DEM centre proxy. Inventory protocol only when verified from public metadata table; no non-detections constructed. Four-year station roster too small for original independent species PA gates even at maximum support. No raw coordinates or identifiers exported."
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("NPMS_MONAD_SUMMARY "+json.dumps({k:v for k,v in r.items() if k not in ("source","metadata_tables")},allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--stations",required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.stations,a.out)
