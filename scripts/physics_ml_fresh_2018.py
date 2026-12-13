"""ML-v0.5: new 2018 year, new station blocks, label-independent weather frame.
The primary frozen candidate is the V0.4 augmented-night XGB-offset context
mixture versus its global-weight counterpart. Never learn on 2018.
"""
import argparse,concurrent.futures,hashlib,io,json,pathlib
import numpy as np
import pandas as pd
from scripts import global_visibility as gv
from scripts.satellite_station_panel import inventory
from scripts.satellite_subgrid_audit import solar_regime
from scripts.fresh_global_calendar import blocks,zones,outside
from scripts.external_profile_benchmark import counts,enough
YEAR=2018
KEYS=["STATION","slot"]
CAP=8
PRIOR_SURFACE=("regional2024","global2024","regional2020","global2023","main2019","mountain2019")

def schedule():
    return pd.DatetimeIndex([pd.Timestamp(year=YEAR,month=m,day=d,hour=h,tz="UTC")
        for m in range(1,13) for d in (1,8,15,22) for h in (0,6,12,18)])

def choose(h,banned_ids,banned_blocks):
    q=h.copy()
    q["block"]=blocks(q.LON,q.LAT);q["zone"]=zones(q.LON,q.LAT)
    q=q[outside(q.LON,q.LAT)&~q.id.isin(banned_ids)&~q.block.isin(banned_blocks)].copy()
    q["band"]=np.select([q["ELEV(M)"].ge(1500),q["ELEV(M)"].ge(500)],[2,1],default=0)
    q["rank"]=q.id.map(lambda s:hashlib.sha256(("kiri-ml-v05-2018:"+s).encode()).hexdigest())
    # High elevations get priority within each block; all selection uses metadata.
    # One site per block overall; no weather-dependent replacement.
    return q.sort_values(["band","rank"],ascending=[False,True]).drop_duplicates("block").groupby(["zone","band"],sort=True).head(CAP).copy()

def query_frame(plan):
    if plan["year"]!=YEAR or not pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True)).equals(schedule()):
        raise ValueError("wrong frozen year/schedule")
    d=pd.DataFrame(plan["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE",
        "LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    if d.STATION.duplicated().any() or d.block.duplicated().any():raise ValueError("duplicate site or block")
    if not np.isfinite(d[["LONGITUDE","LATITUDE","ELEVATION"]].to_numpy(float)).all():
        raise ValueError("invalid metadata")
    if set(blocks(d.LONGITUDE,d.LATITUDE))!=set(d.block):raise ValueError("wrong block")
    d=d[["STATION","LONGITUDE","LATITUDE","ELEVATION","block","zone","band"]]
    q=d.merge(pd.DataFrame({"slot":schedule()}),how="cross")
    q["nominal_illumination"]=solar_regime(q)
    q=q[q.nominal_illumination.eq("night")].copy()
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    if q.duplicated(KEYS).any():raise ValueError("duplicate station-slot")
    return q.reset_index(drop=True)

def plan(prior,weather,out):
    prior=pathlib.Path(prior);weather=pathlib.Path(weather)
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    banned=set();bb=set();sources=[]
    for name in PRIOR_SURFACE:
        x=pd.read_csv(weather/name/"surface_route_pairs.csv.gz",dtype={"STATION":str},
                      usecols=["STATION","LONGITUDE","LATITUDE"])
        if not np.isfinite(x[["LONGITUDE","LATITUDE"]].to_numpy(float)).all():raise ValueError("invalid prior coordinates")
        banned.update(x.STATION);bb.update(blocks(x.LONGITUDE,x.LATITUDE));sources.append(name)
    # Exclude prior planned stations as well as actual weather rows. The
    # prior artifacts are from the major surface-probability panels, not all
    # project studies. For source lists with no coordinates, recover metadata.
    plans=sorted(prior.rglob("plan.json"))
    if len(plans)<7:raise ValueError("incomplete prior plan set")
    for path in plans:
        p=json.loads(path.read_text())
        for s in p.get("sites",[]):
            banned.add(str(s["id"]))
            if "LON" in s and "LAT" in s and np.isfinite([s["LON"],s["LAT"]]).all():
                bb.update(blocks([s["LON"]],[s["LAT"]]))
        for s in p.get("selected",[]):
            if isinstance(s,(list,tuple)) and len(s):
                banned.add(str(s[0]).split("/")[-1].split(".")[0])
    for path in prior.rglob("station_plan.csv"):
        banned.update(pd.read_csv(path,usecols=["id"],dtype=str).id)
    with gv.session() as s:
        inv=inventory(s,YEAR)
        h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    prev=h[h.id.isin(banned)&h.LAT.between(-90,90)&h.LON.between(-180,180)]
    bb.update(blocks(prev.LON,prev.LAT))
    h=h[h.id.isin(inv)&h.LAT.between(-90,90)&h.LON.between(-180,180)&
        h["ELEV(M)"].between(-100,5000)&(h.BEGIN<=20181231)&(h.END>=20180101)].drop_duplicates("id")
    q=choose(h,banned,bb);q["source_key"]=q.id.map(inv)
    info=dict(status="new_2018_outcome_blind_plan",year=YEAR,schedule=schedule().astype(str).tolist(),
        prior_surface_sources=sources,prior_plan_count=len(plans),excluded_ids=sorted(banned),
        excluded_blocks=sorted(bb),sites=q[["id","LAT","LON","ELEV(M)","block","zone","band","source_key"]].to_dict("records"))
    f=query_frame(info)
    (out/"plan.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    # Surface wrapper accepts an explicitly unknown dummy label. No observed
    # outcome enters weather acquisition.
    f.assign(fog=np.nan).to_csv(out/"queries.csv.gz",index=False)
    r=dict(status=info["status"],sites=len(q),zones=int(q.zone.nunique()),night_slots=len(f),
        by_elevation={str(k):int(v) for k,v in q.band.value_counts().items()},excluded_ids=len(banned),excluded_blocks=len(bb))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    if len(q)<100 or q.zone.nunique()<12:raise RuntimeError("insufficient independent geography")

def acquire(planroot,out,shard):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    f=query_frame(p);sites=pd.DataFrame(p["sites"]).sort_values("id").iloc[shard::4]
    gv.YEAR=YEAR;rows=[];ledger=[]
    def one(r):
        q,m=gv.process((r["source_key"],r["zone"]))
        q=q[q.STATION.eq(r["id"])&q.slot.isin(schedule())].copy()
        q=q[q.LATITUDE.between(-90,90)&q.LONGITUDE.between(-180,180)&q.ELEVATION.between(-100,5000)]
        q["report_geometry_match"]=(q.LATITUDE-r["LAT"]).abs().le(.001)&((q.LONGITUDE-r["LON"]+180)%360-180).abs().le(.001)&(q.ELEVATION-r["ELEV(M)"]).abs().le(10)
        # Preserve all actual reports for the fixed schedule; geometry failures
        # are not silently removed from the planned denominator.
        q["report_night"]=solar_regime(q)=="night"
        m.update(station=r["id"],scheduled_rows=len(q))
        return q,m
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures={ex.submit(one,r):r for r in sites.to_dict("records")}
        for fut in concurrent.futures.as_completed(futures):
            r=futures[fut]
            try:q,m=fut.result();rows.append(q)
            except Exception as e:m=dict(status="failed",station=r["id"],error=repr(e))
            ledger.append(m)
    if not rows:raise RuntimeError("no station reports")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(KEYS).any():raise ValueError("duplicate observations")
    d.to_csv(out/"scheduled.csv.gz",index=False)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    q=d.merge(f[KEYS],on=KEYS,how="inner",validate="one_to_one")
    keep=q.report_geometry_match&q.report_night&q.fog.isin([0,1])
    print(json.dumps(dict(shard=shard,planned=len(sites),downloaded=sum(r["status"]=="ok" for r in ledger),
        night_reports=len(q),known_matched=int(keep.sum()),fog=int(q.loc[keep,"fog"].sum()))),flush=True)
    if sum(r["status"]=="ok" for r in ledger)<.8*len(sites):raise RuntimeError("archive support gate")

def merge(planroot,shards,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    f=query_frame(p)
    paths=sorted(pathlib.Path(shards).rglob("scheduled.csv.gz"))
    if len(paths)!=4:raise ValueError("four observation shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str},low_memory=False) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.isin(schedule()).all() or set(d.STATION)-{s["id"] for s in p["sites"]}:
        raise ValueError("wrong observations")
    v=f.merge(d[KEYS+["fog","report_geometry_match","report_night"]],on=KEYS,how="left",validate="one_to_one")
    v["fog"]=v.fog.where(v.report_geometry_match.eq(True)&v.report_night.eq(True))
    q=v[v.fog.isin([0,1])].copy()
    v.to_csv(out/"calendar.csv.gz",index=False)
    (out/"plan.json").write_text(json.dumps(p,indent=2))
    r=dict(status="2018_matched_label_support",planned_sites=int(f.STATION.nunique()),planned_night_slots=len(f),
        labelled=counts(q),passes_label_gate=enough(q,30),high=counts(q[q.ELEVATION.ge(1500)]))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    # An insufficient support result remains a report, not a changed protocol.

def evaluate(parent,gate,planroot,panel,surface,out):
    import joblib,scipy,sklearn,xgboost as xgb
    from scripts.physics_ml_residual import prepare,supported,predict_all,auc_delta
    from scripts.physics_ml_context_gate import add_mixture
    from scripts.physics_ml_temporal_anchor import score
    from scripts.weather_only_transfer import SETS
    from scripts.external_profile_benchmark import paired_delta
    from kiri.exposure_bounds import summarize_stations,summarize
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);gate=pathlib.Path(gate)
    spec=json.loads((parent/"summary.json").read_text())
    versions=dict(numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
        sklearn=sklearn.__version__,xgboost=xgb.__version__,joblib=joblib.__version__)
    if spec["status"]!="exploratory_physics_ml_offset_benchmark" or spec["versions"]!=versions:
        raise ValueError("frozen runtime mismatch")
    gs=json.loads((gate/"gates.json").read_text())
    p=json.loads((pathlib.Path(planroot)/"plan.json").read_text())
    if p!=json.loads((pathlib.Path(panel)/"plan.json").read_text()):raise ValueError("plan mismatch")
    f=query_frame(p)
    if set(f.STATION)&set(p["excluded_ids"]) or set(f.block)&set(p["excluded_blocks"]):raise ValueError("prior overlap")
    d=pd.read_csv(surface,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or d.fog.notna().any():raise ValueError("weather must be label independent")
    for field in ("LONGITUDE","LATITUDE","ELEVATION"):
        chk=d[KEYS+[field]].merge(f[KEYS+[field]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
        if not np.allclose(chk[field],chk[field+"_plan"],rtol=0,atol=1e-10):raise ValueError("metadata mismatch")
    for k in set(sum(SETS.values(),[])):d[k]=pd.to_numeric(d[k],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d=supported(prepare(d.drop(columns=["fog"])))
    frozen=joblib.load(parent/"models.joblib")["night"]
    report=dict(status="frozen_2018_night_transfer",parent_run=49044492743,gate_run=49047380313,
        planned_slots=len(f),weather_supported_rows=len(d),scopes={},
        warning="Fresh year and station/block exclusion relative to the listed main probability panels, not every project study. Same-time ERA5 is reanalysis, not forecast. Calendar station visibility target, not true occupancy or annual area climatology.")
    # Obtain all frozen predictions and mixture weights before reading labels.
    predictions={}
    for scope,b in frozen.items():
        v=d.copy()
        for k,q in predict_all(b,v).items():v["p_"+k]=q
        if "night:"+scope in gs:
            for learner,gg in gs["night:"+scope].items():v=add_mixture(v,learner,gg)
        predictions[scope]=v
    labels=pd.read_csv(pathlib.Path(panel)/"calendar.csv.gz",dtype={"STATION":str})
    labels.slot=pd.to_datetime(labels.slot,utc=True,errors="raise")
    if labels.duplicated(KEYS).any() or len(labels)!=len(f) or not labels.fog.dropna().isin([0,1]).all():
        raise ValueError("invalid labels")
    if set(zip(labels.STATION,labels.slot))!=set(zip(f.STATION,f.slot)):raise ValueError("label frame mismatch")
    f=f.merge(labels[KEYS+["fog"]],on=KEYS,how="left",validate="one_to_one")
    known=f[f.fog.notna()]
    prev=spec["regimes"]["night"]["reference_prevalence"]
    tables=[];stations=[]
    for scope,v in predictions.items():
        cols=[k for k in v if k.startswith("p_")]
        full=f.merge(v[KEYS+cols],on=KEYS,how="left",validate="one_to_one")
        complete=full[cols].notna().all(axis=1)
        te=full[complete&full.fog.notna()].copy()
        te["transfer_block"]=te.block
        r=dict(known=counts(known),matched=counts(te),label_coverage=len(te)/len(known) if len(known) else 0.,
            gate_available="night:"+scope in gs,groups={},calendar={})
        report["scopes"][scope]=r
        r["status"]="evaluated" if r["label_coverage"]>=.8 and enough(te,30) else "blocked_label_or_weather_support"
        for col in cols:
            w=full[KEYS+["fog",col]].rename(columns={col:"p"})
            w["supported"]=w.p.notna()
            s=summarize_stations(w)
            r["calendar"][col]=summarize(s)
            stations.append(s.assign(scope=scope,model=col))
        if r["status"]=="evaluated":
            for name,q in [("all",te),("elevation_ge500",te[te.ELEVATION.ge(500)]),("elevation_ge1500",te[te.ELEVATION.ge(1500)])]:
                m=dict(counts=counts(q),gate=enough(q,30),models={},paired={})
                r["groups"][name]=m
                if not len(q):continue
                m["models"]={k:score(q,k,prev) for k in cols}
                if m["gate"]:
                    for a,b in [("p_xgb_offset","p_context_xgb_offset"),("p_global_xgb_offset","p_context_xgb_offset"),
                                ("p_physics_calibrated","p_context_xgb_offset")]:
                        if a in q and b in q:
                            m["paired"][a+"__"+b]={g:dict(brier=paired_delta(q,a,b,g,draws=400),auc=auc_delta(q,a,b,g))
                                for g in ("STATION","day","transfer_block")}
        tables.append(full.assign(scope=scope))
        compact={k:dict(counts=z["counts"],gate=z["gate"],models={m:dict(auc=x.get("metrics",{}).get("roc_auc"),
            bss=x.get("metrics",{}).get("brier_skill"),rho=x.get("station_rank",{}).get("spearman"),
            full_calendar_rho=r["calendar"][m].get("rate_diagnostics",{}).get("raw_mean_vs_known_observed_rho")) for m,x in z["models"].items()},
            paired=z["paired"]) for k,z in r["groups"].items()}
        print(json.dumps(dict(scope=scope,status=r["status"],gate_available=r["gate_available"],coverage=r["label_coverage"],groups=compact),allow_nan=False),flush=True)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.concat(tables,ignore_index=True).to_csv(out/"predictions.csv.gz",index=False)
    pd.concat(stations,ignore_index=True).to_csv(out/"station_exposure.csv.gz",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    def args(mode,names):
        a=sub.add_parser(mode)
        for k in names:a.add_argument("--"+k,required=True)
        return a
    args("plan",["prior","weather","out"])
    a=args("acquire",["planroot","out"]);a.add_argument("--shard",type=int,required=True)
    args("merge",["planroot","shards","out"])
    args("evaluate",["parent","gate","planroot","panel","surface","out"])
    a=p.parse_args();kw=vars(a);mode=kw.pop("mode")
    {"plan":plan,"acquire":acquire,"merge":merge,"evaluate":evaluate}[mode](**kw)
