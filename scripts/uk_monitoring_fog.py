"""Pinned monitoring tables, real geometry/annual-index support, no fabricated PA.
Do not export raw data, site coordinates, species-site matrices, or observer IDs.
"""
import argparse,hashlib,io,json,pathlib,re,tempfile,zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from pyproj import Transformer
from kiri.fog_monitoring import bng_precision,station_join,complete_indices,compare,YEARS
from kiri.fog_paired_biology import oriented_pairs
from scripts.uk_standardized_survey_inventory import SOURCES,ATTRIBUTION,acquire,session
from scripts.japan_inverse_environment import acquire_dem,sample
from scripts.inverse_sdm_real_pilot import session as climate_session

MEMBERS={
 "npms":{
 "occurrences_2015to2025.csv":"fd4fd59b822dcd91a5a9e94cddb05cf0b251150a49234f190f048dc044f50ec4",
 "sampleattributes_2015to2025.csv":"0fcaa36e28f53bb390030452358337f51035131d9678f3f6de3412853ebbdb2b",
 "locations_2015to2025.csv":"39af88d41318eb4f0ac629911fdc57949eed953db01c7420d33fc6e1178c9970",
 "sampleinfowithlatlong_2015to2025.csv":"930e127b7a91a556c52d4694ea6217861685fadf47f58f84294cf28c8db97754",
 "dominscores.csv":"34cf13833cd031085946d2ad8dced89fb9c899eff84648694b18f4511d3ffc0e"},
 "ukbms_indices":{"ukbmssiteindices2024.csv":"fbfc45b590b10178cc084aa5017f63933b49dabdddbf3ee31db737f5b813d823"},
 "ukbms_sites":{"ukbmssitelocationdata2024.csv":"1e3d7abb5a094c6a2d194038f7476034d78a514511dfef789088d24f0ede8ffd"}}
DOCS={"npms":"8a8a7a1a4d99bdc3d322798cb554117f48efd9fba00e97657c320b0b1939830a",
 "ukbms_indices":"a19404b67706d1cd37b66f56e52646549581b409e319d443a7aad6164ce79324",
 "ukbms_sites":"e2cdb6d450633d816a4aafa26e2a2e1d46e346f150e56e305fb208d2da49433e"}

def acquire_tables(source,root):
    uid,_=SOURCES[source];p=root/(source+".zip")
    a=acquire(session(),"https://data-package.ceh.ac.uk/data/"+uid+".zip",p,250_000_000)
    tables={};docs=[]
    with zipfile.ZipFile(p) as z:
        if sum(x.file_size for x in z.infolist())>1_000_000_000:raise ValueError("expanded archive cap")
        for name,digest in MEMBERS[source].items():
            nn=[x for x in z.namelist() if pathlib.PurePosixPath(x).name==name]
            if len(nn)!=1:raise ValueError("unexpected table member")
            raw=z.read(nn[0])
            if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("member SHA changed: "+name)
            try:d=pd.read_csv(io.BytesIO(raw),encoding="utf-8-sig",dtype=str,low_memory=False)
            except UnicodeDecodeError:d=pd.read_csv(io.BytesIO(raw),encoding="cp1252",dtype=str,low_memory=False)
            tables[name]=d
        dd=[x for x in z.namelist() if x.endswith(".docx")]
        if len(dd)!=1:raise ValueError("documentation member")
        b=z.read(dd[0])
        if hashlib.sha256(b).hexdigest()!=DOCS[source]:raise ValueError("documentation SHA changed")
        with zipfile.ZipFile(io.BytesIO(b)) as f:
            e=ET.fromstring(f.read("word/document.xml"))
        for p in e.findall(".//{*}p"):
            t="".join(v.text or "" for v in p.findall(".//{*}t")).strip()
            if t:docs.append(t)
    # Public metadata text only. Short relevant excerpts aid human protocol
    # review; never display any sample table row.
    keywords=r"site.index|negative|\-1\b|\-999|zero|survey.level|survey.id|target|grid.reference|precision|coordinate|record.status|domin"
    excerpts=[x[:700] for x in docs if re.search(keywords,x,re.I)][:40]
    return tables,dict(source=source,doi="10.5285/"+uid,archive_sha256=a["sha256"],member_sha256=MEMBERS[source],
        documentation_sha256=DOCS[source],documentation_excerpts=excerpts,attribution=ATTRIBUTION[source])

def ids(x):
    # Normalize integer site codes but preserve noninteger original strings.
    q=x.astype("string").str.strip()
    return q.str.replace(r"^0+(?=\d+$)","",regex=True)

def bng_corner(x):
    v=re.sub(r"\s+","",str(x)).upper()
    m=re.fullmatch(r"([A-HJ-Z]{2})(\d{2}|\d{4}|\d{6}|\d{8}|\d{10})",v)
    if not m:return np.nan,np.nan,np.nan
    letters="ABCDEFGHJKLMNOPQRSTUVWXYZ"
    l1,l2=map(letters.index,m.group(1))
    e=((l1-2)%5)*5+l2%5;n=19-(l1//5)*5-l2//5
    if not 0<=e<=6 or not 0<=n<=12:return np.nan,np.nan,np.nan
    k=len(m.group(2))//2;size=10**(5-k)
    return e*100000+int(m.group(2)[:k])*size,n*100000+int(m.group(2)[k:])*size,size

def grid_consistent(q,grid):
    a=np.array([bng_corner(x) for x in grid],float)
    # For latitude-derived points allow 10m CRS transformation tolerance.
    return np.isfinite(a).all(axis=1)&(q.east>=a[:,0]-10)&(q.east<=a[:,0]+a[:,2]+10)&(q.north>=a[:,1]-10)&(q.north<=a[:,1]+a[:,2]+10)

def get_weather(path):
    w=pd.read_csv(path,dtype={"station":str})
    if len(w)!=128 or w.station.duplicated().any():raise ValueError("station roster")
    w["complete_weather"]=w[[str(y) for y in YEARS]].notna().all(axis=1)
    if int(w.complete_weather.sum())!=77:raise ValueError("four-year weather support")
    return w

def matches(q,w,root):
    h=acquire_dem(climate_session(),root)
    if h!="c52cdf0e838909876ef0082c6b955a985e70accf13315f813519d0a68f380cca":raise ValueError("DEM digest")
    q=q.copy()
    q["elevation"]=sample(root/"wc2.1_5m_elev.tif",q)
    q.loc[~q.elevation.between(-100,5000),"elevation"]=np.nan
    return {r:station_join(q,w,r*1000) for r in (5,10)}

def pair_tables(root):
    res={}
    for label,filename,strong,n in [
        ("annual","annual_climate_pairs.csv",False,24),
        ("seasonal","annual_plus_seasonality_pairs.csv",False,None),
        ("strong_annual","annual_climate_pairs.csv",True,18)]:
        d=pd.read_csv(pathlib.Path(root)/filename,dtype={"a":str,"b":str})
        if len(d)!=62:raise ValueError("V0.12 table size")
        q=oriented_pairs(d,strong);q=q[q.study_region.eq("british_isles")]
        if n is not None and len(q)!=n:raise ValueError("British weather-pair count")
        res[label]=q
    return res

def metric_counts(x):
    return {str(k):int(v) for k,v in x.value_counts(dropna=False).items()}

def ukbms(w,root,pairroot,candidatepath,out):
    t,m=acquire_tables("ukbms_sites",root);s=t["ukbmssitelocationdata2024.csv"]
    t,n=acquire_tables("ukbms_indices",root);d=t["ukbmssiteindices2024.csv"]
    if len(s)!=6082 or len(d)!=821300:raise ValueError("V0.15 denominator")
    print("MONITORING_DOCUMENTATION "+json.dumps([m,n],allow_nan=False),flush=True)
    s=s.assign(site=ids(s.Site_Number),east=pd.to_numeric(s.Easting,errors="coerce"),
        north=pd.to_numeric(s.Northing,errors="coerce"),length=pd.to_numeric(s.Length,errors="coerce"),
        sections=pd.to_numeric(s.N_sections,errors="coerce"))
    if s.site.isna().any() or s.site.duplicated().any():raise ValueError("site key")
    s["uncertainty"]=s.Gridreference.map(bng_precision)
    s["grid_consistent"]=grid_consistent(s,s.Gridreference)
    d=d.rename(columns={"SITE_CODE":"site","SPECIES_CODE":"sp","SPECIES":"name","YEAR":"year","SITE_INDEX":"value"})
    d["site"]=ids(d.site);d["year"]=pd.to_numeric(d.year,errors="coerce")
    d["value"]=pd.to_numeric(d.value,errors="coerce")
    if d[["site","sp","year"]].isna().any(axis=None):raise ValueError("index keys")
    name=d.groupby("sp").name.agg(lambda x:sorted(set(x.dropna()))[0]).to_dict()
    recent=d[d.year.isin(YEARS)].copy()
    valid=recent[np.isfinite(recent.value)&recent.value.ge(0)]
    broad=valid.groupby(["site","year"]).sp.nunique().unstack().reindex(columns=YEARS).fillna(0).ge(10).all(axis=1)
    s["multispecies_proxy"]=s.site.map(broad).eq(True)&s.sections.gt(0)&s.length.gt(0)
    q=s[s.Survey_type.eq("UKBMS")&s.grid_consistent&s.uncertainty.le(500)&
        s.east.between(0,700000)&s.north.between(0,1300000)].copy()
    tr=Transformer.from_crs(27700,4326,always_xy=True)
    q["lon"],q["lat"]=tr.transform(q.east.to_numpy(),q.north.to_numpy())
    q=q[q.lat.between(49,60)&q.lon.between(-11,3)].copy()
    p=matches(q,w,root);pairs=pair_tables(pairroot)
    cands=pd.read_csv(candidatepath,dtype={"sp":str})
    cands=cands[cands.concordant_exploratory_share_signal.eq(True)]
    if len(cands)!=104 or cands.sp.nunique()!=80:raise ValueError("frozen candidate family")
    old=set(cands.species_name.dropna())
    wide=complete_indices(recent)
    r=dict(status="survey_index_support_and_paired_contrasts",sources=[m,n],
        input_sites=len(s),input_indices=len(d),recent_indices=len(recent),recent_negative_codes=metric_counts(recent.loc[recent.value.lt(0),"value"]),
        recent_explicit_zero=int(recent.value.eq(0).sum()),
        duplicate_recent_keys=int(recent.duplicated(["site","sp","year"],keep=False).sum()),
        recent_unmatched_site_rows=int((~recent.site.isin(s.site)).sum()),
        complete_four_year_species_sites=len(wide),complete_four_year_sites=int(wide.site.nunique()),
        eligible_bng_sites=len(q),eligible_multispecies_proxy_sites=int(q.multispecies_proxy.sum()),
        weather_pairs={k:len(v) for k,v in pairs.items()},analyses=[])
    results=[]
    for radius,g in p.items():
        a=g[g.reason.eq("")]
        rep=dict(radius_km=radius,geometry_weather_supported_sites=len(a),stations=int(a.station.nunique()),
            complete_index_sites=int(a.site.isin(wide.site).sum()),blocked=metric_counts(g.loc[g.reason.ne(""),"reason"]))
        print("UKBMS_SUPPORT "+json.dumps(rep),flush=True)
        for scope in ("multispecies_transect_like","all_ukbms"):
            b=a[a.multispecies_proxy] if scope.startswith("multi") else a
            for scheme,z in pairs.items():
                for normalize in (False,True):
                    c=compare(wide,b,z,normalize)
                    if len(c):
                        c["species_name"]=c.sp.map(name);c["gbif_candidate_exact_name"]=c.species_name.isin(old)
                        c["radius_km"]=radius;c["scope"]=scope;c["scheme"]=scheme;c["per_km_sensitivity"]=normalize
                        results.append(c)
                    tested=c[c.status.eq("tested")] if "status" in c else c
                    pos=tested[tested.replicated_index_contrast.eq(True)] if "replicated_index_contrast" in tested else tested.iloc[:0]
                    x=dict(**rep,scope=scope,scheme=scheme,per_km_sensitivity=normalize,
                        candidate_species_rows=len(c),tested=len(tested),replicated=len(pos),
                        replicated_exact_gbif_candidates=int(pos.get("gbif_candidate_exact_name",pd.Series(dtype=bool)).sum()))
                    r["analyses"].append(x)
                    print("UKBMS_PANEL "+json.dumps(x,allow_nan=False),flush=True)
    (pd.concat(results,ignore_index=True) if results else pd.DataFrame(columns=["sp","status"])).to_csv(out/"index_species_contrasts.csv",index=False)
    return r

def npms(w,root,out):
    t,m=acquire_tables("npms",root)
    print("MONITORING_DOCUMENTATION "+json.dumps(m,allow_nan=False),flush=True)
    s=t["sampleinfowithlatlong_2015to2025.csv"];o=t["occurrences_2015to2025.csv"];a=t["sampleattributes_2015to2025.csv"];l=t["locations_2015to2025.csv"]
    if (len(s),len(o),len(a),len(l))!=(27611,271701,293561,5360):raise ValueError("V0.15 denominator")
    if s.id.isna().any() or s.id.duplicated().any() or l.location_id.duplicated().any():raise ValueError("sample/location key")
    s=s.rename(columns={"id":"site","LATITUDE":"lat","LONGITUDE":"lon"})
    s["year"]=pd.to_datetime(s.date_start,errors="coerce",dayfirst=True,format="mixed").dt.year
    s["lat"]=pd.to_numeric(s.lat,errors="coerce");s["lon"]=pd.to_numeric(s.lon,errors="coerce")
    s["uncertainty"]=s.entered_sref.map(bng_precision)
    q=s[s.year.isin(YEARS)&s.lat.between(49,60)&s.lon.between(-11,3)&s.uncertainty.le(500)].copy()
    tr=Transformer.from_crs(4326,27700,always_xy=True)
    q["east"],q["north"]=tr.transform(q.lon.to_numpy(),q.lat.to_numpy())
    q=q[grid_consistent(q,q.entered_sref)].copy()
    q=q[q.location_id.isin(l.location_id)]
    p=matches(q,w,root)
    # Inspect only aggregate protocol/status counts, not private attribute values.
    captions=metric_counts(a.caption)
    protocol={}
    for c in a.caption.dropna().unique():
        if re.search(r"survey|habitat|plot.type|recording.level|method",c,re.I) and not re.search(r"observer|recorder|name|comment|notes|description",c,re.I):
            z=a.loc[a.caption.eq(c),"text_value"]
            if z.nunique()<=50:protocol[str(c)]=metric_counts(z)
    r=dict(status="survey_sample_support_only",source=m,input_samples=len(s),input_occurrences=len(o),input_locations=len(l),
        orphan_occurrences=int((~o.sample_id.isin(s.site)).sum()),
        orphan_attributes=int((~a.sample_id.isin(s.site)).sum()),unparsed_dates=int(s.year.isna().sum()),
        samples_2021_24=int(s.year.isin(YEARS).sum()),eligible_bng_samples=len(q),
        record_status_counts=metric_counts(o.record_status),survey_id_counts=metric_counts(s.survey_id),
        attribute_captions=captions,protocol_attribute_counts=protocol,analyses=[])
    for radius,g in p.items():
        b=g[g.reason.eq("")];z=o[o.sample_id.isin(b.site)]
        row=dict(radius_km=radius,weather_matched_samples=len(b),locations=int(b.location_id.nunique()),
            stations=int(b.station.nunique()),occurrence_rows=len(z),taxa=int(z.taxonversionkey.nunique()),
            samples_with_occurrences=int(z.sample_id.nunique()),record_status_counts=metric_counts(z.record_status),
            survey_id_counts=metric_counts(b.survey_id),blocked=metric_counts(g.loc[g.reason.ne(""),"reason"]))
        r["analyses"].append(row);print("NPMS_SUPPORT "+json.dumps(row,allow_nan=False),flush=True)
    return r

def run(source,stationpath,pairroot,candidatepath,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    w=get_weather(stationpath)
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp)
        r=ukbms(w,root,pairroot,candidatepath,out) if source=="ukbms" else npms(w,root,out)
    r["warning"]="Survey indices are relative, not absolute population sizes. No negative/missing indices recoded to zero. UKBMS type includes targeted surveys; multispecies/sections/length filter is only a transect-like proxy, not verified protocol. Paired geography and later years reused, not observer-independent, no causal adaptation claim. NPMS support audit only, no species absence or cover interpretation until target-list/status review. Station fog label rate not measured site exposure."
    (out/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False))
    print("MONITORING_SUMMARY "+json.dumps(r,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",required=True,choices=("ukbms","npms"))
    for k in ("stations","pairs","candidates","out"):p.add_argument("--"+k,required=True)
    a=p.parse_args();run(a.source,a.stations,a.pairs,a.candidates,a.out)
