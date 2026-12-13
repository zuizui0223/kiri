"""Acquire only documented public CC-BY RIS files, then audit support."""
import argparse,hashlib,json,pathlib,tempfile
from urllib.parse import urlparse
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from kiri.ris_fog_support import FOCUS,site_ids,unique_keys,summarize_focal
from kiri.fog_monitoring import bng_precision,station_join
from kiri.fog_observation_support import validate_ledger
from scripts.uk_monitoring_fog import grid_consistent

PACKAGE="e523f293-6eb1-41f5-a912-d6456ed30f88"
API="https://data.rothamsted.ac.uk/api/3/action/package_show"
RESOURCES={"counts":"348bdaad-39e3-4232-859d-db61f6dfbc55",
           "sites":"ab87add0-fdef-4a73-8dee-cafc82856485",
           "visits":"58b620b6-6416-4e1b-9c58-f0ca70c619b8"}
CAPS={"counts":100*1024**2,"sites":2*1024**2,"visits":2*1024**2}
DOI="10.23637/rothamsted.98852"

def acquire(root,out):
    r=requests.get(API,params={"id":PACKAGE},timeout=(20,90))
    r.raise_for_status()
    j=r.json()
    if j.get("success") is not True:raise ValueError("public package query failed")
    p=j["result"]
    meta=dict(id=p.get("id"),title=p.get("title"),private=p.get("private"),state=p.get("state"),
        license_id=p.get("license_id"),license_title=p.get("license_title"),license_url=p.get("license_url"),
        metadata_modified=p.get("metadata_modified"),doi=DOI)
    (out/"source_metadata.json").write_text(json.dumps(meta,indent=2))
    license_text=" ".join(str(p.get(k,"")).lower() for k in ("license_id","license_title","license_url"))
    if p.get("id")!=PACKAGE or p.get("private") is not False or p.get("state")!="active":
        raise ValueError("package not confirmed public and active")
    if not ("cc-by" in license_text or "creativecommons.org/licenses/by/4.0" in license_text or
            ("creative commons attribution" in license_text and "4.0" in license_text)):
        raise ValueError("CC BY license not confirmed")
    if "nc" in str(p.get("license_id","")).lower() or "nd" in str(p.get("license_id","")).lower():
        raise ValueError("unexpected license restriction")
    resources={x["id"]:x for x in p["resources"]}
    ledger=[];tables={}
    for name,id in RESOURCES.items():
        x=resources[id]
        url=x["url"];u=urlparse(url)
        if u.scheme!="https" or u.hostname!="data.rothamsted.ac.uk" or str(x.get("format","")).upper()!="CSV":
            raise ValueError("unexpected public resource URL or format")
        path=root/(name+".csv")
        h=hashlib.sha256();n=0
        with requests.get(url,stream=True,timeout=(20,120)) as resp:
            resp.raise_for_status()
            with path.open("wb") as f:
                for b in resp.iter_content(1024*1024):
                    n+=len(b)
                    if n>CAPS[name]:raise ValueError("fixed resource size cap")
                    h.update(b);f.write(b)
        encoding="utf-8-sig"
        try:t=pd.read_csv(path,dtype=str,encoding=encoding,low_memory=False)
        except UnicodeDecodeError:
            encoding="cp1252";t=pd.read_csv(path,dtype=str,encoding=encoding,low_memory=False)
        tables[name]=t
        rr=dict(resource=name,id=id,url=url,bytes=n,sha256=h.hexdigest(),encoding=encoding,rows=len(t),columns=t.columns.tolist())
        ledger.append(rr);print("RIS_RESOURCE "+json.dumps(rr),flush=True)
        (out/"resource_ledger.json").write_text(json.dumps(ledger,indent=2))
    return tables,meta

def keys(t,site,year=None):
    q=t.copy();q["site"]=site_ids(q[site])
    if year:
        v=pd.to_numeric(q[year],errors="coerce")
        q["year"]=v.where(v.between(1968,2016)&v.eq(np.floor(v))).astype("Int64")
    return q

def run(weather,historical,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    report=dict(status="blocked_source_or_schema",doi=DOI,
        attribution="Blumgart D, Botham M, Rosa M, Bell J (2022), Rothamsted Research, doi:10.23637/rothamsted.98852 (CC BY 4.0).",
        warning="Support audit only. Historic trap positions/uncertainty and survey completeness codes not yet validated for biological modeling. No missing species record interpreted as absence, no historical station availability extrapolated, no effect or occupancy fit, no raw counts or survey coordinates exported.")
    def finish():
        (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
        print("RIS_SUMMARY "+json.dumps(report,allow_nan=False),flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            t,meta=acquire(pathlib.Path(tmp),out)
        except (requests.RequestException,ValueError,KeyError) as ex:
            report["reason"]=repr(ex)[:500];finish();return
        c=t["counts"];s=t["sites"];v=t["visits"]
        # Exact documented resource columns. Do not guess the meaning of
        # unrecognized sampling completeness or fill any absent rows.
        schema={"counts":{"CalYear","RIS.TrapCode","Code.RISgeneric","binomial","Annual_count"},
                "sites":{"SITE","Improved_latitude","Improved_longitude","Improved_altitude","Improved_grid_ref"},
                "visits":{"SITE","Year","Complete_type_Paul"}}
        missing={name:sorted(cols-set(t[name])) for name,cols in schema.items() if not cols<=set(t[name])}
        if missing:
            report["missing_columns"]=missing;finish();return
        s=keys(s,"SITE");s,audit_s=unique_keys(s,["site"])
        v=keys(v,"SITE","Year");v["completeness"]=v.Complete_type_Paul.astype("string").str.strip()
        v,audit_v=unique_keys(v[["site","year","completeness"]],["site","year"])
        c=keys(c,"RIS.TrapCode","CalYear")
        c["species"]=c.binomial.astype("string").str.strip().str.replace(r"\s+"," ",regex=True)
        c["value"]=pd.to_numeric(c.Annual_count,errors="coerce")
        c["species_code"]=site_ids(c["Code.RISgeneric"])
        total=dict(rows=len(c),species=int(c.species.nunique()),sites=int(c.site.nunique()),years=int(c.year.nunique()),
            raw_zero=int(c.value.eq(0).sum()),raw_positive=int(c.value.gt(0).sum()),raw_negative=int(c.value.lt(0).sum()))
        z=c[c.species.isin(FOCUS)][["site","year","species","species_code","value"]].copy()
        z,audit_c=unique_keys(z,["site","year","species"])
        report.update(status="public_RIS_schema_and_historical_overlap_audit",source=meta,all_counts=total,
            site_key_audit=audit_s,visit_key_audit=audit_v,focal_key_audit=audit_c,
            visit_status_counts={str(k):int(n) for k,n in v.completeness.value_counts(dropna=False).items()},
            explicit_focal_codes={name:sorted(z.loc[z.species.eq(name),"species_code"].dropna().unique().tolist()) for name in FOCUS})
        if any(len(x)>1 for x in report["explicit_focal_codes"].values()):
            report["status"]="blocked_ambiguous_species_codes";finish();return
        for col,k in (("lat","Improved_latitude"),("lon","Improved_longitude"),("elevation","Improved_altitude")):
            s[col]=pd.to_numeric(s[k],errors="coerce")
        a=s[s.lat.between(49,61)&s.lon.between(-11,3)].copy()
        a["uncertainty"]=a.Improved_grid_ref.map(bng_precision)
        a["east"],a["north"]=Transformer.from_crs(4326,27700,always_xy=True).transform(a.lon.to_numpy(),a.lat.to_numpy())
        a["grid_consistent"]=grid_consistent(a,a.Improved_grid_ref)
        w=pd.read_csv(weather,dtype={"station":str})
        if len(w)!=237 or w.station.duplicated().any():raise ValueError("V0.19 roster")
        w["complete_weather"]=True # geometry only; historical support joined separately
        h=pd.read_csv(historical,dtype={"station":str})
        if len(h)!=456:raise ValueError("V0.22 historical archive")
        f=validate_ledger(h);f=f[f.year.isin([2015,2016])]
        report.update(coordinate_sites=len(a),grid_precision_500m_sites=int((a.grid_consistent&a.uncertainty.le(500)).sum()),
                      archive_supported_2015_2016_station_years=len(f))
        panels=[]
        for radius in (5,10):
            for scope in ("reported_point_upper_bound","grid_consistent_500m"):
                b=a.assign(uncertainty=0.) if scope.startswith("reported_point") else a[a.grid_consistent&a.uncertainty.le(500)].copy()
                if len(b):
                    m=station_join(b,w,radius*1000)
                    m=m[m.reason.eq("")].copy()
                else:m=pd.DataFrame(columns=["site","station"])
                r=dict(radius_km=radius,scope=scope,geometry_sites=len(m),geometry_stations=int(m.station.nunique()),
                       species=summarize_focal(z,v,m,f))
                panels.append(r);print("RIS_SUPPORT "+json.dumps(r,allow_nan=False),flush=True)
        report["panels"]=panels
    finish()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("weather","historical","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.weather,a.historical,a.out)
