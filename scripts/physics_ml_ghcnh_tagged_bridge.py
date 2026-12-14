"""V0.34: tagged weather code lexical bridge on fixed discovery and new stations.

No production decoder. MW/AW numeric suffix hypothesis is evaluated separately
from official documentation review. AU is not mapped into either family.
"""
import argparse,concurrent.futures,hashlib,json,pathlib,re,subprocess
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.physics_ml_ghcnh_migration_audit import BASE,fetch
from scripts.physics_ml_ghcnh_report_bridge import WX,candidate,aliases_for,old_reports,collapse,summarize
from scripts.physics_ml_disjoint_reference_2017 import read,GEO
from scripts.fresh_global_calendar import blocks,zones
from kiri.satellite_metrics import solar_elevation

# Only lexical normalization, not semantic interpretation of prefixes.
PATTERN=re.compile(r"(?P<tag>[+-]?[A-Z]+):(?P<number>\d{1,2})")
CAP=72

def suffix_code(v):
    s=str(v).strip()
    m=PATTERN.fullmatch(s)
    if m and int(m["number"])<99:return str(int(m["number"]))
    return s

def normalize(d):
    q=d.copy()
    for k in WX:q[k]=q[k].map(suffix_code)
    return q

def select(meta,pilot):
    q=meta[meta.metadata_matches.eq(1)&meta.GHCN_ID.notna()&meta.GHCN_ID.ne("")].copy()
    q=q[~q.GHCN_ID.duplicated(keep=False)]
    q["block"]=blocks(q.LONGITUDE,q.LATITUDE);q["zone"]=zones(q.LONGITUDE,q.LATITUDE)
    q=q[~q.STATION.isin(pilot.STATION)&~q.GHCN_ID.isin(pilot.GHCN_ID)&~q.block.isin(pilot.block)].copy()
    q["band"]=np.select([q.ELEVATION.ge(1500),q.ELEVATION.ge(500)],[2,1],default=0)
    q["rank"]=q.STATION.map(lambda x:hashlib.sha256(("kiri-ml-v034-heldout:"+x).encode()).hexdigest())
    q=q.sort_values(["band","rank"],ascending=[False,True]).drop_duplicates("block")
    cap=q.band.map({2:4,1:2,0:2})
    q=q[q.groupby(["zone","band"]).cumcount()<cap].head(CAP)
    return q

def documents(out):
    # Known filenames referenced explicitly by the already verified main PDF.
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    info={}
    for name in ("ghcnh-present-weather-elements.pdf","ghcnh-source-list.pdf","ghcnh_DOCUMENTATION.pdf"):
        errs=[];raw=None;url=None
        for base in (BASE+"/hourly/doc/","https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/"):
            url=base+name
            try:
                with gv.session() as s:raw=gv.get(s,url).content
                if not raw.startswith(b"%PDF"):raise ValueError("not PDF")
                break
            except Exception as e:errs.append(repr(e));raw=None
        if raw is None:
            info[name]=dict(status="failed",errors=errs);continue
        p=out/name;p.write_bytes(raw);t=p.with_suffix(".txt")
        subprocess.run(["pdftotext","-layout",str(p),str(t)],check=True)
        pages=t.read_text(errors="replace").split("\f")
        info[name]=dict(status="ok",url=url,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),
            pages=sum(bool(x.strip()) for x in pages))
        for i,page in enumerate(pages,1):
            ls=page.splitlines();keep=set()
            if name=="ghcnh-present-weather-elements.pdf":
                pat=r"\bFG\b|FZFG|fog|mist|manual|automated|WMO|METAR|\bMW\b|\bAW\b|\bAU\b"
            elif name=="ghcnh-source-list.pdf":pat=r"(^|\s)(220|223|343)(\s|$)"
            else:pat=r"Quality Check Codes|QC \(code|Sources 220|Sources 343|visibility =|Present Weather Code"
            for j,line in enumerate(ls):
                if re.search(pat,line,re.I):keep.update(range(max(0,j-1),min(len(ls),j+3)))
            if keep:print(json.dumps(dict(document=name,page=i,lines=[f"{j+1}: {ls[j]}" for j in sorted(keep)]),ensure_ascii=False),flush=True)
    (out/"summary.json").write_text(json.dumps(info,indent=2))
    print(json.dumps(dict(documentation=info)),flush=True)
    return info

def plan(parent,bridge,loss,out):
    parent,bridge,loss,out=map(pathlib.Path,(parent,bridge,loss,out));out.mkdir(parents=True,exist_ok=True)
    m=json.loads((loss/"summary.json").read_text())
    if m["status"]!="retrospective_ghcnh_positive_loss_diagnostic" or m["old_positives"]!=550 or m["first_block_counts"].get("weather_lexical")!=534:
        raise ValueError("V0.33 identity")
    p=pd.read_csv(parent/"pilot_plan.csv",dtype={"STATION":str,"GHCN_ID":str,"block":str,"zone":str})
    a=pd.read_csv(parent/"station_crosswalk_candidates.csv",dtype={"STATION":str,"GHCN_ID":str})
    if len(p)!=14 or len(a)!=425 or int(a.metadata_matches.eq(1).sum())!=353:raise ValueError("V0.31 identity")
    p["block"]=blocks(p.LONGITUDE,p.LATITUDE);p["zone"]=zones(p.LONGITUDE,p.LATITUDE)
    p["band"]=np.select([p.ELEVATION.ge(1500),p.ELEVATION.ge(500)],[2,1],default=0)
    q=select(a,p)
    if len(q)<20 or q.zone.nunique()<5:raise ValueError("metadata holdout support")
    z=pd.concat([p.assign(cohort="discovery"),q.assign(cohort="holdout")],ignore_index=True)
    if z.STATION.duplicated().any() or z.GHCN_ID.duplicated().any() or set(p.block)&set(q.block):raise ValueError("cohort overlap")
    z[["STATION","GHCN_ID"]+GEO+["block","zone","band","cohort"]].to_csv(out/"plan.csv",index=False)
    r=dict(status="fixed_tagged_code_bridge_plan",discovery=len(p),holdout=len(q),holdout_zones=int(q.zone.nunique()),
        holdout_high1500=int(q.band.eq(2).sum()),holdout_band_counts={str(k):int(v) for k,v in q.band.value_counts().items()})
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

def fast_collapse(n):
    keys=["time","report_type"]
    dup=n.duplicated(keys,keep=False)
    u=n[~dup].assign(duplicate_conflict=False)
    if dup.any():u=pd.concat([u,collapse(n[dup],keys)],ignore_index=True)
    return u

def pair(old,new,mode):
    o=old[["STATION","slot","time","report_type","fog","visibility_m"]].copy()
    n=fast_collapse(new)
    if mode=="exact":
        keys=["time","report_type"]
        n=n.drop(columns=["slot","offset"])
    elif mode=="hourly":
        keys=["slot"]
        n=n.sort_values(["offset","time","report_type"]).drop_duplicates("slot")
    else:raise ValueError("match mode")
    if n.duplicated(keys).any() or o.duplicated(keys).any():raise ValueError("nonunique report keys")
    j=o.merge(n,on=keys,how="left",validate="one_to_one",suffixes=("_old","_new"),indicator=True)
    j["old_known"]=j.fog.notna();j["new_known"]=j.fog_candidate.notna();j["joint"]=j.old_known&j.new_known
    j["agree"]=j.joint&j.fog.eq(j.fog_candidate)
    j["old_pos"]=j.fog.eq(1);j["new_pos"]=j.fog_candidate.eq(1)
    j["tp"]=j.old_pos&j.new_pos;j["fn"]=j.old_pos&j.fog_candidate.eq(0)
    j["fp"]=j.fog.eq(0)&j.new_pos;j["tn"]=j.fog.eq(0)&j.fog_candidate.eq(0)
    j["new_missing_old_pos"]=j.old_pos&~j.new_known
    j["new_missing_old_neg"]=j.fog.eq(0)&~j.new_known
    j["new_known_old_unknown"]=~j.old_known&j.new_known
    j["visibility_joint"]=j.visibility_m_old.notna()&j.visibility_m_new.notna()
    j["visibility_exact"]=j.visibility_joint&(j.visibility_m_old-j.visibility_m_new).abs().le(1e-6)
    return j

def hourly_rates(old,new,r):
    # Unlike the old-report left join, retain successor-only nominal hours too.
    year=2024
    h=pd.date_range("2024-01-01","2025-01-01",freq="h",inclusive="left",tz="UTC")
    mask=solar_elevation(h,r["LONGITUDE"],r["LATITUDE"])<=-5
    n=fast_collapse(new).sort_values(["offset","time","report_type"]).drop_duplicates("slot")
    if old.slot.duplicated().any() or n.slot.duplicated().any():raise ValueError("hour identity")
    a=old.set_index("slot").fog.reindex(h).to_numpy(float)[mask]
    b=n.set_index("slot").fog_candidate.reindex(h).to_numpy(float)[mask]
    ak=np.isfinite(a);bk=np.isfinite(b);both=ak&bk
    def freq(x,m):return float(x[m].mean()) if m.any() else None
    return dict(n=len(a),old_known=int(ak.sum()),new_known=int(bk.sum()),joint_known=int(both.sum()),
        old_positive=int(np.nansum(a)),new_positive=int(np.nansum(b)),
        old_only_known=int((ak&~bk).sum()),new_only_known=int((bk&~ak).sum()),
        old_only_positive=int(((a==1)&~bk).sum()),new_only_positive=int(((b==1)&~ak).sum()),
        old_coverage=float(ak.mean()),new_coverage=float(bk.mean()),
        old_rate=freq(a,ak),new_rate=freq(b,bk),old_joint_rate=freq(a,both),new_joint_rate=freq(b,both))

def worker(r,src,meta,hist,parent,out):
    sid=r["STATION"];gid=r["GHCN_ID"]
    o=old_reports(r,src)
    o=o[solar_elevation(o.slot.dt,o.LONGITUDE,o.LATITUDE)<=-5].copy()
    if r["cohort"]=="discovery":
        d=pd.read_csv(parent/f"pilot_{sid}_2024.csv.gz",dtype=str,keep_default_na=False,low_memory=False)
        d.time=pd.to_datetime(d.time,utc=True,errors="coerce")
    else:d=fetch(sid,gid,2024)
    if not d.ISD_STATION.eq(sid).all() or not d.GHCN_ID.eq(gid).all():raise ValueError("archive identity")
    aliases=aliases_for(r,meta,hist)
    results=[];rates=[];tables=[]
    for variant,raw in [("original",d),("tagged_suffix",normalize(d))]:
        n=candidate(raw,r,aliases,"legacy_qc")
        for mode in ("exact","hourly"):
            j=pair(o,n,mode)
            rec=dict(STATION=sid,cohort=r["cohort"],zone=r["zone"],band=int(r["band"]),
                     variant=variant,match_mode=mode,**summarize(j))
            results.append(rec)
            j["cohort"]=r["cohort"];j["variant"]=variant;j["match_mode"]=mode
            j["zone"]=r["zone"];j["band"]=int(r["band"])
            # Keep only compact matched keys and endpoints, not the full raw dataset.
            tables.append(j[[k for k in ("STATION","slot","slot_old","time","time_old","report_type","report_type_old","fog","fog_candidate","_merge","cohort","variant","match_mode","zone","band") if k in j]])
        rates.append(dict(STATION=sid,cohort=r["cohort"],zone=r["zone"],band=int(r["band"]),
            variant=variant,**hourly_rates(o,n,r)))
    return results,rates,tables

def audit(parent,bridge,source,root,shard,out):
    parent,bridge,source,root,out=map(pathlib.Path,(parent,bridge,source,root,out));out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(root/"plan.csv",dtype={"STATION":str,"GHCN_ID":str,"zone":str,"block":str})
    p=p.sort_values("STATION").iloc[shard::4].copy()
    src=read(source/"source_rows.csv.gz")
    if (len(src),src.STATION.nunique())!=(16266,425):raise ValueError("source identity")
    meta=pd.read_csv(parent/"station_list.csv",dtype=str,keep_default_na=False)
    hist=pd.read_csv(bridge/"legacy_history.csv",dtype=str,keep_default_na=False)
    hist["id"]=hist.USAF.str.zfill(6)+hist.WBAN.str.zfill(5)
    for k in ("LAT","LON","ELEV(M)","BEGIN","END"):hist[k]=pd.to_numeric(hist[k],errors="coerce")
    rows=[];rates=[];tables=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        jobs={ex.submit(worker,r,src,meta,hist,parent,out):r for r in p.to_dict("records")}
        for fu in concurrent.futures.as_completed(jobs):
            r=jobs[fu]
            try:
                a,b,c=fu.result();rows.extend(a);rates.extend(b);tables.extend(c)
                l=dict(STATION=r["STATION"],cohort=r["cohort"],status="ok")
                for rec in a:
                    if rec["match_mode"]=="exact":
                        print(json.dumps(rec,allow_nan=False),flush=True)
            except Exception as e:l=dict(STATION=r["STATION"],cohort=r["cohort"],status="failed",error=repr(e))
            ledger.append(l);print(json.dumps(l),flush=True)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if rows:pd.DataFrame(rows).to_csv(out/"comparison.csv",index=False)
    if rates:pd.DataFrame(rates).to_csv(out/"hourly_rates.csv",index=False)
    if tables:pd.concat(tables,ignore_index=True).to_csv(out/"matched_endpoints.csv.gz",index=False)
    print(json.dumps(dict(shard=shard,planned=len(p),verified=sum(x["status"]=="ok" for x in ledger))),flush=True)

COUNT_FIELDS=["rows","old_known","new_known","joint","agree","old_pos","new_pos","tp","fn","fp","tn",
    "new_missing_old_pos","new_missing_old_neg","new_known_old_unknown","visibility_joint","visibility_exact","matched"]

def aggregate(q):
    r={k:int(q[k].sum()) for k in COUNT_FIELDS}
    r["sites"]=len(q)
    for k,a,b in [("joint_agreement","agree","joint"),("positive_recovery","tp","old_pos"),
                   ("known_recovery","joint","old_known"),("visibility_agreement","visibility_exact","visibility_joint")]:
        r[k]=r[a]/r[b] if r[b] else None
    r["positive_sites"]=int(q.old_pos.gt(0).sum())
    r["recovered_positive_sites"]=int(q.tp.gt(0).sum())
    # Avoid claiming a high joint agreement if unknown positives were discarded.
    r["equal_positive_site_recovery"]=float((q.loc[q.old_pos.gt(0),"tp"]/q.loc[q.old_pos.gt(0),"old_pos"]).mean()) if q.old_pos.gt(0).any() else None
    return r

def merge(root,shards,doc,out):
    root,shards,doc,out=map(pathlib.Path,(root,shards,doc,out));out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(root/"plan.csv",dtype={"STATION":str,"GHCN_ID":str})
    led=sorted(shards.rglob("ledger.csv"))
    if len(led)!=4:raise ValueError("four shards")
    l=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in led],ignore_index=True)
    if l.STATION.duplicated().any() or set(l.STATION)!=set(p.STATION):raise ValueError("ledger denominator")
    paths=sorted(shards.rglob("comparison.csv"))
    q=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in paths],ignore_index=True) if paths else pd.DataFrame()
    rates=sorted(shards.rglob("hourly_rates.csv"))
    a=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in rates],ignore_index=True) if rates else pd.DataFrame()
    report=dict(status="provisional_tagged_code_overlap_audit",documentation=json.loads((doc/"summary.json").read_text()),
        planned=len(p),verified=int(l.status.eq("ok").sum()),cohorts={},groups={},
        warning="Numeric suffix extraction in separate MW/AW fields is a lexical hypothesis, not production semantics. Source IDs, QC assumptions and report rules remain unchanged. AU ignored as in V0.32. Discovery reused; held-out stations selected only by geography but all from 2024 source network. No 2025 evaluation or migration approval.")
    for cohort,g in p.groupby("cohort"):
        ok=l[l.STATION.isin(g.STATION)]
        report["cohorts"][cohort]=dict(planned=len(g),verified=int(ok.status.eq("ok").sum()),zones=int(g.zone.nunique()),high1500=int(g.band.eq(2).sum()))
    if len(q):
        if q.duplicated(["STATION","variant","match_mode"]).any() or set(q.STATION)!=set(l[l.status.eq("ok")].STATION):raise ValueError("comparison denominator")
        if not q.groupby("STATION").size().eq(4).all():raise ValueError("variant support")
        for (cohort,variant,mode),g in q.groupby(["cohort","variant","match_mode"]):
            key=":".join((cohort,variant,mode));r=aggregate(g)
            if cohort=="discovery" and variant=="original" and mode=="exact":
                if (r["rows"],r["old_pos"],r["joint"],r["tp"])!=(39097,550,29580,0):raise ValueError("V0.32 replay")
            report["groups"][key]=r
            print(json.dumps(dict(group=key,**r),allow_nan=False),flush=True)
        q.to_csv(out/"station_comparison.csv",index=False)
    if len(a):
        if a.duplicated(["STATION","variant"]).any():raise ValueError("rate denominator")
        for (cohort,variant),g in a.groupby(["cohort","variant"]):
            common=g.old_rate.notna()&g.new_rate.notna()
            dense=common&g.old_coverage.ge(.7)&g.new_coverage.ge(.7)
            r=dict(sites=len(g),common_rate_sites=int(common.sum()),dense_both_sites=int(dense.sum()),
                old_only_positive=int(g.old_only_positive.sum()),new_only_positive=int(g.new_only_positive.sum()))
            for name,mask in [("common",common),("dense",dense)]:
                e=g.loc[mask,"new_rate"]-g.loc[mask,"old_rate"]
                r[name]=dict(n=len(e),bias=float(e.mean()) if len(e) else None,rmse=float(np.sqrt((e**2).mean())) if len(e) else None)
            report["groups"][cohort+":"+variant+":annual_night_report_rate"]=r
            print(json.dumps(dict(group=cohort+":"+variant+":annual_night_report_rate",**r),allow_nan=False),flush=True)
        a.to_csv(out/"hourly_rates.csv",index=False)
    l.to_csv(out/"ledger.csv",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(dict(status=report["status"],cohorts=report["cohorts"],documentation=report["documentation"]),allow_nan=False),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,ks in [("documents",["out"]),("plan",["parent","bridge","loss","out"]),
        ("audit",["parent","bridge","source","root","out"]),("merge",["root","shards","doc","out"])]:
        a=sub.add_parser(mode)
        for k in ks:a.add_argument("--"+k,required=True)
        if mode=="audit":a.add_argument("--shard",type=int,choices=range(4),required=True)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
