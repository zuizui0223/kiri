"""V0.32: empirical ISD/GHCNh bridge; provisional decoding hypotheses only.

No model fit, no 2025 skill test. Preserve known/unknown and source provenance.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib,re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.physics_ml_ghcnh_migration_audit import BASE,VARS,normalize_id
from scripts.physics_ml_disjoint_reference_2017 import read,KEYS,GEO
from kiri.satellite_metrics import solar_elevation

RULES={"legacy_qc":{"0","1","4","5"},"qc1":{"1"}}
WX=[v for v in VARS if v.startswith(("pres_wx_MW","pres_wx_AW"))]
ROUTINE={"FM12","FM15"}
EXPECTED_SOURCE={"ISD":"343","WMO":"220","ICAO":"223"}

def source_kind(value,sid,aliases):
    if normalize_id(value)==sid:return "ISD"
    return aliases.get(str(value).strip())

def aliases_for(r,meta,history):
    # Accept alias only with unique successor metadata and old history identity.
    m=meta[meta.GHCN_ID.eq(r["GHCN_ID"])]
    if len(m)!=1:return {}
    old=history[history.id.eq(r["STATION"])].copy()
    old=old[(old.LAT-r["LATITUDE"]).abs().le(.001)&
            ((old.LON-r["LONGITUDE"]+180)%360-180).abs().le(.001)&
            (old["ELEV(M)"]-r["ELEVATION"]).abs().le(10)&
            old.BEGIN.le(20241231)&old.END.ge(20240101)]
    if not len(old):return {}
    z=m.iloc[0];a={}
    w=str(z.WMO_ID).strip()
    if re.fullmatch(r"\d{5}",w) and r["STATION"][:6]==w+"0" and meta.WMO_ID.eq(w).sum()==1:
        a["WMO-"+w]="WMO"
    icao=str(z.ICAO).strip().upper()
    if re.fullmatch(r"[A-Z][A-Z0-9]{3}",icao) and meta.ICAO.eq(icao).sum()==1 and set(old.ICAO.dropna())=={icao}:
        a["ICAO-"+icao]="ICAO"
    return a

def numeric_code(v):
    s=str(v).strip()
    return int(s) if re.fullmatch(r"\d{1,2}",s) and int(s)<99 else None

def candidate(d,r,aliases,rule):
    """Provisional same-source, same-report-type decoder; no AU recoding."""
    d=d.copy()
    needed=set(["time"]+GEO+[v+s for v in ["visibility"]+WX for s in ("","_Source_Station_ID","_Source_Code","_Report_Type","_Quality_Code")])
    if not needed<=set(d):raise ValueError("missing successor fields")
    xyz=d[GEO].apply(pd.to_numeric,errors="coerce")
    ok=(xyz.LATITUDE-r["LATITUDE"]).abs().le(.001)&((xyz.LONGITUDE-r["LONGITUDE"]+180)%360-180).abs().le(.001)&(xyz.ELEVATION-r["ELEVATION"]).abs().le(10)
    d=d[ok&d.time.notna()&d.visibility_Report_Type.isin(ROUTINE)].copy()
    kind=d.visibility_Source_Station_ID.map(lambda v:source_kind(v,r["STATION"],aliases))
    d=d[kind.notna()&d.visibility_Source_Code.eq(kind.map(EXPECTED_SOURCE))].copy()
    d["source_kind"]=kind.loc[d.index]
    d["report_type"]=d.visibility_Report_Type
    d["visibility_m"]=pd.to_numeric(d.visibility,errors="coerce")*1000.
    valid=d.visibility_Quality_Code.isin(RULES[rule])&d.visibility_m.between(0,160000)
    d["visibility_m"]=d.visibility_m.where(valid)
    lists=[];invalid=[]
    for v in WX:
        nonblank=d[v].ne("")
        same=(d[v+"_Source_Station_ID"].eq(d.visibility_Source_Station_ID)&
              d[v+"_Source_Code"].eq(d.visibility_Source_Code)&
              d[v+"_Report_Type"].eq(d.report_type))
        accepted=d[v+"_Quality_Code"].isin(RULES[rule])
        c=d[v].map(numeric_code)
        invalid.append(nonblank&(~same|~accepted|c.isna()))
        lists.append(c.where(nonblank&same&accepted))
    codes=pd.concat(lists,axis=1);codes.columns=WX
    bad=pd.concat(invalid,axis=1).any(axis=1)
    mw=[k for k in WX if "_MW" in k];aw=[k for k in WX if "_AW" in k]
    d["mw"]=[";".join(str(int(v)) for v in x if pd.notna(v)) for x in codes[mw].itertuples(index=False,name=None)]
    d["aw"]=[";".join(str(int(v)) for v in x if pd.notna(v)) for x in codes[aw].itertuples(index=False,name=None)]
    d["wx_conflict"]=bad
    d["au_present"]=d[[v for v in VARS if "_AU" in v and v in d]].ne("").any(axis=1)
    def parse(s):return list(map(int,s.split(";"))) if s else []
    d["fog_candidate"]=[gv.fog(v,parse(m),parse(a)) if not b else np.nan for v,m,a,b in zip(d.visibility_m,d.mw,d.aw,bad)]
    d["slot"]=d.time.dt.round("h");d["offset"]=(d.time-d.slot).abs().dt.total_seconds()/60
    d=d[d.offset.le(20)].copy()
    cols=["time","slot","report_type","source_kind","visibility_m","mw","aw","wx_conflict","au_present","fog_candidate","offset"]
    return d[cols]

def collapse(d,keys):
    # All candidate records at a matched report key must agree, including unknown.
    rows=[]
    for _,g in d.groupby(keys,sort=False,dropna=False):
        r=g.iloc[0].to_dict()
        for k in ("visibility_m","fog_candidate","mw","aw"):
            if g[k].nunique(dropna=False)>1:
                r["fog_candidate"]=np.nan
                r["visibility_m"]=np.nan
                r["mw"]="";r["aw"]=""
                r["duplicate_conflict"]=True
                break
        else:r["duplicate_conflict"]=False
        rows.append(r)
    return pd.DataFrame(rows,columns=list(d.columns)+["duplicate_conflict"])

def old_reports(r,source):
    gv.YEAR=2024
    sid=r["STATION"]
    d,_=gv.process((f"2024/{sid}.csv","bridge"))
    s=source[source.STATION.eq(sid)]
    z=s[KEYS+["time","fog"]+GEO].merge(d[KEYS+["time","fog"]+GEO],on=KEYS,
        how="left",validate="one_to_one",suffixes=("","_old"),indicator=True)
    if not z._merge.eq("both").all() or not z.time.eq(z.time_old).all():raise ValueError("source report replay")
    for k in GEO+["fog"]:
        if not np.allclose(z[k],z[k+"_old"],rtol=0,atol=1e-10,equal_nan=True):raise ValueError("source replay "+k)
    ok=(d.LATITUDE-r["LATITUDE"]).abs().le(.001)&((d.LONGITUDE-r["LONGITUDE"]+180)%360-180).abs().le(.001)&(d.ELEVATION-r["ELEVATION"]).abs().le(10)
    d=d[ok].copy()
    d["report_type"]=d.REPORT_TYPE.str.replace("-","",regex=False)
    return d

def compare(old,new,rule,mode):
    o=old[["STATION","slot","time","report_type","fog","visibility_m","manual_weather_codes","automated_weather_codes"]].copy()
    if mode=="exact":
        keys=["time","report_type"]
        n=collapse(new,keys).drop(columns=["slot","offset"])
    else:
        keys=["slot"]
        n=collapse(new,["time","report_type"]).sort_values(["offset","time","report_type"]).drop_duplicates("slot")
    if n.duplicated(keys).any() or o.duplicated(keys).any():raise ValueError("nonunique report match")
    j=o.merge(n,on=keys,how="left",validate="one_to_one",suffixes=("_old","_new"),indicator=True)
    oldk=j.fog.notna();newk=j.fog_candidate.notna();both=oldk&newk
    j["rule"]=rule;j["match_mode"]=mode
    j["old_known"]=oldk;j["new_known"]=newk
    j["joint"]=both
    j["agree"]=both&j.fog.eq(j.fog_candidate)
    j["old_pos"]=j.fog.eq(1);j["new_pos"]=j.fog_candidate.eq(1)
    j["tp"]=j.old_pos&j.new_pos;j["fn"]=j.old_pos&j.fog_candidate.eq(0)
    j["fp"]=j.fog.eq(0)&j.new_pos;j["tn"]=j.fog.eq(0)&j.fog_candidate.eq(0)
    j["new_missing_old_pos"]=j.old_pos&~newk
    j["new_missing_old_neg"]=j.fog.eq(0)&~newk
    j["new_known_old_unknown"]=~oldk&newk
    vm=j.visibility_m_old.notna()&j.visibility_m_new.notna()
    j["visibility_joint"]=vm;j["visibility_exact"]=vm&(j.visibility_m_old-j.visibility_m_new).abs().le(1e-6)
    return j

def summarize(j):
    out=dict(rows=len(j),sites=int(j.STATION.nunique()))
    for k in ("old_known","new_known","joint","agree","old_pos","new_pos","tp","fn","fp","tn","new_missing_old_pos","new_missing_old_neg","new_known_old_unknown","visibility_joint","visibility_exact"):
        out[k]=int(j[k].sum())
    out["matched"]=int(j._merge.eq("both").sum())
    for name,n,d in [("common_agreement",out["agree"],out["joint"]),
        ("positive_recovery_including_unknown",out["tp"],out["old_pos"]),
        ("sensitivity_on_joint",out["tp"],out["tp"]+out["fn"]),
        ("specificity_on_joint",out["tn"],out["tn"]+out["fp"]),
        ("visibility_agreement",out["visibility_exact"],out["visibility_joint"])]:
        out[name]=n/d if d else None
    return out

def inspect_docs(out):
    # Archive actual NOAA documentation objects, without inferring their contents.
    files=[];errors=[]
    try:
        with gv.session() as s:
            root=ET.fromstring(gv.get(s,BASE,params={"list-type":"2","prefix":"hourly/doc/","max-keys":"1000"}).content)
            keys=[x.text for x in root.findall(".//{*}Key")]
            (out/"doc_inventory.json").write_text(json.dumps(keys,indent=2))
            for k in keys:
                name=k.rsplit("/",1)[-1]
                if not re.search(r"document|readme|codebook|format|quality|source.code",name,re.I) or not name.lower().endswith((".txt",".pdf",".csv",".md",".xlsx")):continue
                try:
                    raw=gv.get(s,BASE+"/"+k).content
                    if len(raw)>15_000_000:raise ValueError("document cap")
                    target=out/"documentation";target.mkdir(exist_ok=True)
                    (target/name).write_bytes(raw)
                    files.append(dict(key=k,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
                except Exception as e:errors.append(dict(key=k,error=repr(e)))
    except Exception as e:errors.append(dict(error=repr(e)))
    return dict(files=files,errors=errors)

def run(parent,source,out):
    parent,source,out=map(pathlib.Path,(parent,source,out));out.mkdir(parents=True,exist_ok=True)
    p=json.loads((parent/"summary.json").read_text())
    if p["status"]!="ghcnh_migration_audit" or (p["pilot_sites"],p["successful_files"],p["exact_time_visibility_source_rows_2024"])!=(14,27,197):raise ValueError("V0.31 identity")
    plan=pd.read_csv(parent/"pilot_plan.csv",dtype={"STATION":str,"GHCN_ID":str})
    src=read(source/"source_rows.csv.gz")
    if len(plan)!=14 or plan.STATION.duplicated().any() or (len(src),src.STATION.nunique())!=(16266,425):raise ValueError("frozen source")
    meta=pd.read_csv(parent/"station_list.csv",dtype=str,keep_default_na=False)
    with gv.session() as s:raw=gv.get(s,gv.HISTORY).content
    (out/"legacy_history.csv").write_bytes(raw)
    h=pd.read_csv(io.BytesIO(raw),dtype=str,keep_default_na=False)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","ELEV(M)","BEGIN","END"):h[k]=pd.to_numeric(h[k],errors="coerce")
    report=dict(status="empirical_provisional_ghcnh_bridge",pilot_sites=14,documentation=inspect_docs(out),groups={},stations=[],
        warning="QC and raw MW/AW code equivalence are hypotheses only. Source aliases use historical metadata plus unique geometry; source codes reflect V0.31 observed categories. AU is not decoded. Known/unknown disagreements and unmatched rows preserved. Same-year overlap not independent model validation. No new fog layer or migration approval.")
    allrows=[];ledgers=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        jobs={ex.submit(old_reports,r,src):r for r in plan.to_dict("records")}
        for fu in concurrent.futures.as_completed(jobs):
            r=jobs[fu];sid=r["STATION"]
            try:
                old=fu.result()
                d=pd.read_csv(parent/f"pilot_{sid}_2024.csv.gz",dtype=str,keep_default_na=False,low_memory=False)
                d["time"]=pd.to_datetime(d.time,utc=True,errors="coerce")
                if not d.ISD_STATION.eq(sid).all() or not d.GHCN_ID.eq(r["GHCN_ID"]).all():raise ValueError("pilot archive key")
                aliases=aliases_for(r,meta,h)
                a=old[solar_elevation(old.slot.dt,old.LONGITUDE,old.LATITUDE)<=-5].copy()
                led=dict(STATION=sid,GHCN_ID=r["GHCN_ID"],status="ok",aliases=aliases,old_night_rows=len(a),old_night_positive=int(a.fog.eq(1).sum()))
                for identity,alias in [("exact_id",{}),("metadata_alias",aliases)]:
                    for rule in RULES:
                        n=candidate(d,r,alias,rule)
                        for mode in ("exact","hourly"):
                            j=compare(a,n,rule,mode);j["identity"]=identity
                            j["GHCN_ID"]=r["GHCN_ID"];allrows.append(j)
                ledgers.append(led);print(json.dumps(led),flush=True)
            except Exception as e:
                ledgers.append(dict(STATION=sid,status="failed",error=repr(e)))
                print(json.dumps(ledgers[-1]),flush=True)
    report["stations"]=ledgers
    report["verified_stations"]=sum(x["status"]=="ok" for x in ledgers)
    if allrows:
        q=pd.concat(allrows,ignore_index=True)
        for (identity,rule,mode),j in q.groupby(["identity","rule","match_mode"]):
            k=":".join((identity,rule,mode));r=summarize(j)
            r["per_station"]={sid:summarize(a) for sid,a in j.groupby("STATION")}
            report["groups"][k]=r
            print(json.dumps(dict(group=k,**{k:v for k,v in r.items() if k!="per_station"}),allow_nan=False),flush=True)
        q.to_csv(out/"provisional_report_comparisons.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],verified_stations=report["verified_stations"],documentation=report["documentation"]),allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("parent","source","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
