"""V0.33: trace every lost legacy positive through successor raw fields.

Use only the frozen V0.31/32 overlap archives. No production decoder, model
fit, new target labels or candidate selection.
"""
import argparse,hashlib,json,pathlib,re,subprocess
from collections import Counter
import numpy as np
import pandas as pd
from scripts.physics_ml_ghcnh_report_bridge import WX,ROUTINE,EXPECTED_SOURCE,RULES,source_kind,numeric_code,candidate,compare,summarize
from scripts.physics_ml_ghcnh_migration_audit import VARS
from scripts.physics_ml_disjoint_reference_2017 import GEO

def integer_decimal(v):
    """Pure lexical sensitivity: integer or integer with only zero decimals."""
    s=str(v).strip()
    if not re.fullmatch(r"\d{1,2}(?:\.0+)?",s):return None
    n=int(float(s))
    return n if n<99 else None

def extract_document(root,out):
    path=root/"documentation"/"ghcnh_DOCUMENTATION.pdf"
    raw=path.read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    if sha!="df5694efdc2d498f006a343165bae65701d14809174b9bed660149bd4fe591b7":
        raise ValueError("NOAA documentation hash drift")
    dest=out/"ghcnh_DOCUMENTATION.txt"
    subprocess.run(["pdftotext","-layout",str(path),str(dest)],check=True)
    text=dest.read_text(errors="replace")
    pages=text.split("\f")
    # Preserve page breaks in the full text and print targeted context for review.
    windows=[]
    for i,page in enumerate(pages,1):
        lines=page.splitlines()
        keep=set()
        for j,line in enumerate(lines):
            if re.search(r"pres.w[xX]|present weather|visibility|quality codes|table 3|source code|WMO code|automated weather|manual weather",line,re.I):
                keep.update(range(max(0,j-2),min(len(lines),j+5)))
        if keep:
            windows.append(dict(page=i,lines=[f"{j+1}: {lines[j]}" for j in sorted(keep)]))
    (out/"documentation_excerpts.json").write_text(json.dumps(windows,indent=2))
    for w in windows:
        print(json.dumps(dict(document_page=w["page"],lines=w["lines"]),ensure_ascii=False),flush=True)
    return dict(sha256=sha,bytes=len(raw),text_chars=len(text),pages=len([x for x in pages if x.strip()]))

def raw_diagnostics(d,r,aliases,old):
    xyz=d[GEO].apply(pd.to_numeric,errors="coerce")
    ok=(xyz.LATITUDE-r["LATITUDE"]).abs().le(.001)&((xyz.LONGITUDE-r["LONGITUDE"]+180)%360-180).abs().le(.001)&(xyz.ELEVATION-r["ELEVATION"]).abs().le(10)
    d=d[ok&d.time.notna()].copy()
    # Keep every raw record at the old positive report time, including incompatible provenance.
    by={k:g for k,g in d[d.time.isin(old.time)].groupby("time",sort=False)}
    rows=[];wx=[]
    for o in old.to_dict("records"):
        q=by.get(o["time"],d.iloc[:0])
        row=dict(STATION=r["STATION"],time=o["time"],report_type=o["report_type"],
                 old_fog=o["fog"],old_visibility_m=o["visibility_m_old"],
                 old_mw=o["manual_weather_codes"],old_aw=o["automated_weather_codes"],
                 raw_time_rows=len(q))
        t=q[q.visibility_Report_Type.eq(o["report_type"])].copy()
        row["same_type_rows"]=len(t)
        kinds=t.visibility_Source_Station_ID.map(lambda v:source_kind(v,r["STATION"],aliases))
        v=t[kinds.notna()&t.visibility_Source_Code.eq(kinds.map(EXPECTED_SOURCE))].copy()
        row["accepted_source_rows"]=len(v)
        vis=pd.to_numeric(v.visibility,errors="coerce")*1000.
        quality=v.visibility_Quality_Code.isin(RULES["legacy_qc"])
        finite=vis.between(0,160000)&quality
        row["valid_visibility_rows"]=int(finite.sum())
        row["subkm_rows"]=int((finite&vis.lt(1000)).sum())
        row["raw_weather_fields"]=0;row["same_provenance_fields"]=0
        row["legacy_qc_fields"]=0;row["integer_fields"]=0;row["decimal_integer_fields"]=0
        row["old_positive_code_fields"]=0;row["au_fields"]=0
        for rec in v[finite&vis.lt(1000)].to_dict("records"):
            for name in [k for k in VARS if k!="visibility" and k in rec]:
                value=rec[name]
                if value=="":continue
                is_au="_AU" in name
                same=(rec.get(name+"_Source_Station_ID")==rec["visibility_Source_Station_ID"] and
                      rec.get(name+"_Source_Code")==rec["visibility_Source_Code"] and
                      rec.get(name+"_Report_Type")==rec["visibility_Report_Type"])
                qc=rec.get(name+"_Quality_Code") in RULES["legacy_qc"]
                ci=numeric_code(value);cd=integer_decimal(value)
                wx.append(dict(STATION=r["STATION"],time=o["time"],old_fog=o["fog"],field=name,
                    raw_value=value,source=rec.get(name+"_Source_Station_ID"),source_code=rec.get(name+"_Source_Code"),
                    quality=rec.get(name+"_Quality_Code"),measurement=rec.get(name+"_Measurement_Code"),
                    report_type=rec.get(name+"_Report_Type"),same_provenance=same,legacy_qc=qc,
                    integer=ci,decimal_integer=cd))
                if is_au:row["au_fields"]+=1;continue
                row["raw_weather_fields"]+=1
                row["same_provenance_fields"]+=int(same)
                row["legacy_qc_fields"]+=int(same and qc)
                row["integer_fields"]+=int(same and qc and ci is not None)
                row["decimal_integer_fields"]+=int(same and qc and cd is not None)
                pos=gv_positive(name,cd)
                row["old_positive_code_fields"]+=int(same and qc and pos)
        stages=[("no_exact_time",row["raw_time_rows"]),("report_type",row["same_type_rows"]),
                ("source_identity",row["accepted_source_rows"]),("visibility_quality",row["valid_visibility_rows"]),
                ("visibility_not_subkm",row["subkm_rows"]),("no_MW_AW",row["raw_weather_fields"]),
                ("weather_provenance",row["same_provenance_fields"]),("weather_qc",row["legacy_qc_fields"]),
                ("weather_lexical",row["integer_fields"]),("weather_semantics",row["old_positive_code_fields"])]
        row["first_block"]=next((k for k,n in stages if n==0),"candidate_ambiguous_or_duplicate")
        rows.append(row)
    return pd.DataFrame(rows),pd.DataFrame(wx)

def gv_positive(name,v):
    from scripts import global_visibility as gv
    return v in (gv.MW_POS if "_MW" in name else gv.AW_POS)

def decimal_sensitivity(old,d,r,aliases):
    # Fixed lexical normalization only. Everything else stays V0.32.
    q=d.copy()
    for k in WX:
        q[k]=q[k].map(lambda x:str(integer_decimal(x)) if integer_decimal(x) is not None else x)
    n=candidate(q,r,aliases,"legacy_qc")
    return compare(old,n,"legacy_qc_decimal","exact")

def run(pilot,bridge,out):
    pilot,bridge,out=map(pathlib.Path,(pilot,bridge,out));out.mkdir(parents=True,exist_ok=True)
    b=json.loads((bridge/"summary.json").read_text())
    k="metadata_alias:legacy_qc:exact"
    if b["status"]!="empirical_provisional_ghcnh_bridge" or b["verified_stations"]!=14 or b["groups"][k]["old_pos"]!=550 or b["groups"][k]["tp"]!=0:
        raise ValueError("V0.32 identity")
    doc=extract_document(bridge,out)
    plan=pd.read_csv(pilot/"pilot_plan.csv",dtype={"STATION":str,"GHCN_ID":str})
    old=pd.read_csv(bridge/"provisional_report_comparisons.csv.gz",dtype={"STATION":str,"GHCN_ID":str},low_memory=False)
    old=old[old.identity.eq("metadata_alias")&old.rule.eq("legacy_qc")&old.match_mode.eq("exact")].copy()
    if (len(old),int(old.fog.eq(1).sum()),int(old.joint.sum()))!=(39097,550,29580):raise ValueError("frozen comparison")
    old.time=pd.to_datetime(old.time,utc=True,errors="raise")
    old.slot=pd.to_datetime(old.slot,utc=True,errors="raise")
    if old.duplicated(["STATION","slot"]).any():raise ValueError("old duplicate")
    aliases={x["STATION"]:x["aliases"] for x in b["stations"] if x["status"]=="ok"}
    traces=[];fields=[];sensitivity=[]
    for r in plan.to_dict("records"):
        sid=r["STATION"];o=old[old.STATION.eq(sid)].copy()
        d=pd.read_csv(pilot/f"pilot_{sid}_2024.csv.gz",dtype=str,keep_default_na=False,low_memory=False)
        d.time=pd.to_datetime(d.time,utc=True,errors="coerce")
        if not d.ISD_STATION.eq(sid).all() or not d.GHCN_ID.eq(r["GHCN_ID"]).all():raise ValueError("archive identity")
        p=o[o.fog.eq(1)].copy()
        if len(p):
            t,w=raw_diagnostics(d,r,aliases[sid],p)
            traces.append(t)
            if len(w):fields.append(w)
        q=o[["STATION","slot","time","report_type","fog","visibility_m_old","manual_weather_codes","automated_weather_codes"]].rename(columns={"visibility_m_old":"visibility_m"})
        s=decimal_sensitivity(q,d,r,aliases[sid]);sensitivity.append(s)
        print(json.dumps(dict(STATION=sid,old_positives=len(p),decimal_tp=int(s.tp.sum()),decimal_fn=int(s.fn.sum()),
          decimal_fp=int(s.fp.sum()),decimal_joint=int(s.joint.sum()))),flush=True)
    a=pd.concat(traces,ignore_index=True)
    if len(a)!=550 or a.duplicated(["STATION","time"]).any():raise ValueError("lost-positive denominator")
    a.to_csv(out/"lost_positive_trace.csv.gz",index=False)
    v=pd.concat(fields,ignore_index=True) if fields else pd.DataFrame()
    if len(v):v.to_csv(out/"raw_weather_fields.csv.gz",index=False)
    s=pd.concat(sensitivity,ignore_index=True)
    # Primary label denominator includes all old positives, even missing.
    results=dict(status="retrospective_ghcnh_positive_loss_diagnostic",documentation=doc,
        old_positives=len(a),first_block_counts={k:int(v) for k,v in a.first_block.value_counts().items()},
        per_station=a.groupby("STATION").first_block.value_counts().unstack(fill_value=0).to_dict("index"),
        decimal_only=summarize(s),warning="Raw fields are investigated on inspected old positive labels. No production decoder or inference of code semantics from match rates; lexical sensitivity is diagnostic only. No new-year validation.")
    if len(v):
        results["raw_value_counts"]={k:{str(x):int(n) for x,n in g.raw_value.value_counts().head(30).items()} for k,g in v.groupby("field")}
        results["raw_weather_rows"]=len(v)
    (out/"summary.json").write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results,allow_nan=False),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("pilot","bridge","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
