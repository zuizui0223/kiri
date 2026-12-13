"""Acquire pinned EIDC survey releases; inventory schemas and support, not absences.

Only aggregate table diagnostics, non-sensitive column names and file hashes
are published. No raw survey records, precise site locations or observer data.
"""
import argparse, hashlib, json, pathlib, re, tempfile, zipfile
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

SOURCES={
    "npms":("64caeed0-160f-48f1-b182-cd24a1d7dca8","National Plant Monitoring Scheme 2015–2025"),
    "ukbms_sites":("d7256b49-f2e3-4ae7-907d-af729610c768","UKBMS site locations 2024"),
    "ukbms_indices":("53a1c705-4437-48bb-9bcd-b68977f8edd9","UKBMS site indices 2024"),
}
MAX_BYTES=250_000_000
MAX_EXPANDED=1_000_000_000
ATTRIBUTION={
    "npms":"The National Plant Monitoring Scheme (NPMS) is organised and funded by the UK Centre for Ecology & Hydrology, Botanical Society of Britain and Ireland, Plantlife and the Joint Nature Conservation Committee. The NPMS is indebted to all volunteers who contribute data to the scheme.",
    "ukbms_sites":"Contains UK Butterfly Monitoring Scheme (UKBMS) data © copyright and database right Butterfly Conservation, the UK Centre for Ecology & Hydrology, British Trust for Ornithology, and the Joint Nature Conservation Committee.",
    "ukbms_indices":"Contains UK Butterfly Monitoring Scheme (UKBMS) data © copyright and database right Butterfly Conservation, the UK Centre for Ecology & Hydrology, British Trust for Ornithology, and the Joint Nature Conservation Committee."
}

def session():
    s=requests.Session()
    s.headers["User-Agent"]="kiri-research-survey-inventory/0.15"
    s.mount("https://",HTTPAdapter(max_retries=Retry(total=2,backoff_factor=2,status_forcelist=[429,500,502,503,504],allowed_methods=["GET"])))
    return s

def acquire(s,url,path,cap):
    h=hashlib.sha256();n=0
    with s.get(url,stream=True,timeout=(20,120)) as r:
        r.raise_for_status()
        with path.open("wb") as f:
            for b in r.iter_content(1024*1024):
                n+=len(b)
                if n>cap:raise ValueError("download cap exceeded")
                h.update(b);f.write(b)
    if not zipfile.is_zipfile(path):raise ValueError("response is not a ZIP archive")
    return dict(url=url,bytes=n,sha256=h.hexdigest())

def norm(x):return re.sub(r"[^a-z0-9]","",str(x).casefold())

def column_metrics(d):
    """Do not infer semantic roles from fuzzy column names or reconstruct zeros."""
    aliases={
        "site":{"site","siteid","sitecode","sitereference","sitenumber","transectid"},
        "plot":{"plot","plotid","plotcode","plotidentifier"},
        "sample":{"sampleid","visitid","eventid","surveyid","sample"},
        "species":{"species","speciesid","speciescode","scientificname","taxon","taxonname","taxonid","taxonversionkey"},
        "year":{"year","surveyyear","sampleyear","recordyear","yearofsurvey"},
        "date":{"date","surveydate","sampledate","visitdate","recorddate","startdate"},
        "protocol":{"surveytype","surveylevel","survey","recordinglevel","method","protocol","sitetype","sampletype"},
        "habitat":{"habitat","habitattype","habitatcode","npms habitat","npms habitat type"},
        "latitude":{"lat","latitude","decimallatitude","plotlatitude","sitelatitude","wgs84latitude"},
        "longitude":{"lon","long","longitude","decimallongitude","plotlongitude","sitelongitude","wgs84longitude"},
        "easting":{"easting","eastings","osgreasting","bng easting"},
        "northing":{"northing","northings","osgrnorthing","bng northing"},
        "abundance":{"index","siteindex","abundanceindex","annualindex","count","cover","domin","dominscore","abundance"},
    }
    aliases={k:{norm(v) for v in vv} for k,vv in aliases.items()}
    out={}
    for role,values in aliases.items():
        cc=[x for x in d if norm(x) in values]
        if not cc:continue
        items=[]
        for c in cc:
            x=d[c].dropna()
            q=dict(column=str(c),nonmissing=len(x),distinct=int(x.nunique()))
            if role in {"year","abundance","latitude","longitude","easting","northing"}:
                y=pd.to_numeric(x,errors="coerce").dropna()
                q.update(numeric=len(y),zero=int(y.eq(0).sum()),negative=int(y.lt(0).sum()))
                if role=="year" and len(y):
                    q["year_counts"]={str(int(k)):int(v) for k,v in y[y.between(1900,2030)&y.eq(np.floor(y))].value_counts().sort_index().items()}
                # No coordinate extrema or individual values exported.
            if role in {"protocol","habitat"} and x.nunique()<=40:
                q["counts"]={str(k):int(v) for k,v in x.value_counts().items()}
            items.append(q)
        out[role]=items
    return out

def inspect_zip(path,read_tables=True):
    report=[]
    with zipfile.ZipFile(path) as z:
        members=[x for x in z.infolist() if not x.is_dir()]
        if sum(x.file_size for x in members)>MAX_EXPANDED:raise ValueError("expanded archive cap")
        if len({x.filename for x in members})!=len(members):raise ValueError("duplicate archive names")
        for x in members:
            h=hashlib.sha256()
            with z.open(x) as f:
                for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
            r=dict(name=x.filename,bytes=x.file_size,sha256=h.hexdigest())
            if read_tables and pathlib.PurePosixPath(x.filename).suffix.lower() in {".csv",".tsv",".txt"} and x.file_size<=MAX_BYTES:
                # Text tables only; reject single-column documentation or
                # ambiguous delimiters. Never publish records or sample values.
                sep="\t" if x.filename.lower().endswith(".tsv") else ","
                for enc in ("utf-8-sig","cp1252"):
                    try:
                        with z.open(x) as f:
                            d=pd.read_csv(f,sep=sep,encoding=enc,low_memory=False,dtype=str)
                        if len(d.columns)<2:
                            with z.open(x) as f:d=pd.read_csv(f,sep="\t" if sep=="," else ",",encoding=enc,low_memory=False,dtype=str)
                        if len(d.columns)>=2:
                            r.update(rows=len(d),columns=d.columns.tolist(),diagnostics=column_metrics(d))
                            break
                    except (UnicodeError,pd.errors.ParserError,pd.errors.EmptyDataError) as e:r["parse_error"]=type(e).__name__
            report.append(r)
    return report

def run(source,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    uid,label=SOURCES[source];s=session()
    base="https://data-package.ceh.ac.uk"
    report=dict(source=source,title=label,doi="10.5285/"+uid,
                catalogue="https://catalogue.ceh.ac.uk/documents/"+uid,
                attribution=ATTRIBUTION[source],status="blocked")
    with tempfile.TemporaryDirectory() as tmp:
        p=pathlib.Path(tmp)
        try:
            report["data"]=acquire(s,base+"/data/"+uid+".zip",p/"data.zip",MAX_BYTES)
            report["members"]=inspect_zip(p/"data.zip")
            report["status"]="inventory_complete"
        except Exception as e:report["data_error"]=repr(e)
        try:
            report["documentation"]=acquire(s,base+"/sd/"+uid+".zip",p/"docs.zip",50_000_000)
            report["documentation_members"]=inspect_zip(p/"docs.zip",read_tables=False)
        except Exception as e:report["documentation_error"]=repr(e)
    report["warning"]="Inventory only. NPMS target lists and visit protocols must be interpreted before non-detections; UKBMS missing indices do not imply zero, targeted surveys differ from standard transects. No fog response, site join or independent validation claimed."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("UK_SURVEY_INVENTORY "+json.dumps(report,allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",choices=SOURCES,required=True);p.add_argument("--out",required=True);a=p.parse_args();run(a.source,a.out)
