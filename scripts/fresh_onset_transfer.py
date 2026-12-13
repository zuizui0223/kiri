"""V0.58 independent 2017 test of the V0.57 onset-only odds correction.

No 2017 labels used for site/time selection, predictor acquisition or fitting.
The 2021 model bundle and offset are pinned before any new evaluation.
"""
import argparse,concurrent.futures,io,json,pathlib
import numpy as np
import pandas as pd
from kiri.fresh_transition_calendar import YEAR,CAP,calendar,select
from kiri.era5_transition_calendar import add_lag_features
from kiri.transition_prior import offsets_from_summary,shift_odds
from kiri.fog_transition import propagate
from kiri.fog_run_probability import conditional_coupling,window_probability,observed_windows,smooth
from scripts import global_visibility as gv
from scripts.satellite_station_panel import inventory
from scripts.fresh_global_calendar import blocks,outside
from scripts.era5_transition_benchmark import acquire as acquire_weather
from scripts.fog_transition_benchmark import FS,REQ
from scripts.weather_only_transfer import predict
from scripts.transition_prior_sensitivity import evaluate as assess
KEYS=["STATION","slot"]
POINTS=["baseline","smoothed","raw","onset_only","static_prior"]
RUNS=["independent","fixed_raw","fixed_corrected","raw","onset_only"]
PRIMARY_OFFSET=-0.8083789683808877

def plan(prior,trainplan,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads((pathlib.Path(prior)/"plan.json").read_text())
    t=pd.read_csv(pathlib.Path(trainplan)/"station_plan.csv",dtype={"id":str})
    a=pd.DataFrame(p["sites"])
    if p["year"]!=2019 or len(a)!=520 or len(t)!=240:raise ValueError("wrong prior metadata")
    banned=set(a.id)|set(t.id);blocked=set(a.block)|set(blocks(t.LON,t.LAT))
    with gv.session() as s:
        keys=inventory(s,YEAR);h=pd.read_csv(io.StringIO(gv.get(s,gv.HISTORY).text),dtype=str)
    h["id"]=h.USAF.str.zfill(6)+h.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):h[k]=pd.to_numeric(h[k],errors="coerce")
    h=h[h.id.isin(keys)&h.LAT.between(-90,90)&h.LON.between(-180,180)&h["ELEV(M)"].between(-100,5000)&
       (h.BEGIN<=YEAR*10000+1231)&(h.END>=YEAR*10000+101)].drop_duplicates("id").copy()
    q=select(h,banned,blocked)
    q["source_key"]=q.id.map(keys)
    if len(q)<100 or q.zone.nunique()<12 or set(q.id)&banned or set(q.block)&blocked:raise RuntimeError("insufficient new geometry")
    fields=["id","LON","LAT","ELEV(M)","block","zone","elev_class","source_key"]
    c=calendar()
    spec=dict(status="frozen_2017_temporal_holdout_plan",year=YEAR,sites=q[fields].to_dict("records"),
        schedule=c.assign(slot=c.slot.astype(str)).to_dict("records"),excluded_ids=len(banned),excluded_blocks=len(blocked),
        model_run=49047898112,primary_onset_logodds_offset=PRIMARY_OFFSET)
    (out/"plan.json").write_text(json.dumps(spec,indent=2,allow_nan=False))
    z=q.rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    f=z[["STATION","LONGITUDE","LATITUDE","ELEVATION","block","zone","elev_class"]].merge(c,how="cross")
    f.to_csv(out/"queries.csv.gz",index=False)
    print(json.dumps(dict(status=spec["status"],sites=len(q),zones=int(q.zone.nunique()),hours=len(c),rows=len(f),
      elevation_counts=q.elev_class.value_counts().to_dict(),excluded_ids=len(banned),excluded_blocks=len(blocked))))

def read(path):
    d=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(YEAR).all():raise ValueError("wrong row keys")
    return d
def read_plan(root):
    p=json.loads((pathlib.Path(root)/"plan.json").read_text())
    c=calendar()
    if p["year"]!=YEAR or p["primary_onset_logodds_offset"]!=PRIMARY_OFFSET or p["model_run"]!=49047898112:raise ValueError("plan drift")
    s=pd.DataFrame(p["sites"])
    if s.id.duplicated().any() or s.block.duplicated().any() or not s.source_key.str.startswith(str(YEAR)+"/").all():raise ValueError("site identity")
    f=read(pathlib.Path(root)/"queries.csv.gz")
    expected=s.rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    cols=["STATION","LONGITUDE","LATITUDE","ELEVATION","block","zone","elev_class"]
    q=expected[cols].merge(c,how="cross")
    chk=q.merge(f,on=KEYS,how="left",validate="one_to_one",suffixes=("","_file"))
    if len(f)!=len(q) or "fog" in f:raise ValueError("query denominator")
    for name in cols[1:]+["window","hour_in_window"]:
        if pd.api.types.is_numeric_dtype(chk[name]):
            if not np.allclose(chk[name],chk[name+"_file"],rtol=0,atol=1e-10):raise ValueError("query drift "+name)
        elif not chk[name].eq(chk[name+"_file"]).all():raise ValueError("query drift "+name)
    return s,c,f

def labels(root,out,shard,nshards=4):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    s,c,_=read_plan(root);s=s.sort_values("id").iloc[shard::nshards];gv.YEAR=YEAR
    def one(r):
        d,m=gv.process((r["source_key"],r["zone"]))
        ok=d.STATION.eq(r["id"])&d.slot.isin(c.slot)&outside(d.LONGITUDE,d.LATITUDE)&(d.LATITUDE-r["LAT"]).abs().le(.03)&((d.LONGITUDE-r["LON"]+180)%360-180).abs().le(.03)&(d.ELEVATION-r["ELEV(M)"]).abs().le(100)
        d=d[ok].copy();d=d[np.asarray(blocks(d.LONGITUDE,d.LATITUDE),str)==r["block"]].copy()
        m.update(station=r["id"],matched_rows=len(d))
        return d[KEYS+["time","fog","LATITUDE","LONGITUDE","ELEVATION"]],m
    rows=[];ledger=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        fs={ex.submit(one,r):r for r in s.to_dict("records")}
        for f in concurrent.futures.as_completed(fs):
            try:d,m=f.result();rows.append(d)
            except Exception as e:m=dict(status="failed",station=fs[f]["id"],error=repr(e))
            ledger.append(m)
    pd.DataFrame(ledger).to_csv(out/"ledger.csv",index=False)
    if not rows:raise RuntimeError("no reports")
    d=pd.concat(rows,ignore_index=True)
    if d.duplicated(KEYS).any():raise ValueError("duplicate reports")
    d.to_csv(out/"reports.csv.gz",index=False)
    n=sum(r["status"]=="ok" for r in ledger)
    print(json.dumps(dict(status="2017_new_routine_reports",shard=shard,planned=len(s),downloaded=n,rows=len(d),known=int(d.fog.notna().sum()),fog=int(d.fog.eq(1).sum()))))
    if n<.8*len(s):raise RuntimeError("station acquisition gate")

def evaluate(root,weather,reports,model,out):
    import joblib
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    _,_,f=read_plan(root);model=pathlib.Path(model)
    s=json.loads((model/"summary.json").read_text())
    replay=json.loads((model/"replay.json").read_text())
    if replay["status"]!="verified_2021_frozen_replay" or replay["rows"]!=26100 or s["status"]!="evaluated_era5_only_reused_2021_calendar":raise ValueError("wrong frozen model")
    offsets=offsets_from_summary(s)
    if not np.isclose(offsets["q01"]["offset"],PRIMARY_OFFSET,atol=1e-12,rtol=0):raise ValueError("frozen offset changed")
    bundle=joblib.load(model/"transition_models.joblib")
    if bundle["features"]!=FS or bundle["status"]!="2021_replayed_era5_transition_models":raise ValueError("model drift")
    prev=float(bundle["reference"]);p11=float(bundle["training_persistence"]);strength=float(bundle["coupling_strength"])
    wp=sorted(pathlib.Path(weather).rglob("weather.csv.gz"))
    if len(wp)!=6:raise ValueError("six weather shards")
    w=pd.concat([read(p) for p in wp],ignore_index=True)
    if w.duplicated(KEYS).any() or "fog" in w or not w[KEYS].merge(f[KEYS],on=KEYS,how="left",indicator=True)._merge.eq("both").all():raise ValueError("weather identity")
    d=add_lag_features(f.merge(w,on=KEYS,how="left",validate="one_to_one"))
    d["feature_ok"]=d[REQ+["wind_ms_lag1"]].notna().all(axis=1)&d.hour_in_window.ge(3)
    target=d[d.hour_in_window.ge(3)];te=d[d.feature_ok].copy()
    if len(te)<.8*len(target):raise RuntimeError("weather coverage gate")
    # All predictions are calculated before opening report files.
    te["baseline"]=predict(bundle["base"],te)
    te["q01"]=predict(bundle["transitions"][0],te)
    te["q11"]=predict(bundle["transitions"][1],te)
    te["q01_corrected"]=shift_odds(te.q01,PRIMARY_OFFSET)
    te["static_prior"]=shift_odds(te.baseline,offsets["baseline"]["offset"])
    parts=[];wins={k:[] for k in (2,3,6)}
    for _,v in te.sort_values(KEYS).groupby("STATION",sort=False):
        v=v.copy()
        link=(v.slot.diff().eq(pd.Timedelta(hours=1))&v.window.eq(v.window.shift())).to_numpy()
        v["raw"],v["hours_since_reset"]=propagate(v.q01,v.q11,v.baseline,link)
        v["onset_only"],age=propagate(v.q01_corrected,v.q11,v.baseline,link)
        if not np.array_equal(age,v.hours_since_reset):raise ValueError("reset identity")
        v["smoothed"]=smooth(v.baseline,link,strength)
        parts.append(v)
        p=v.raw.to_numpy();c=v.onset_only.to_numpy();a=v.baseline.to_numpy()
        c0=np.r_[0.,conditional_coupling(p[:-1],p[1:],strength)]
        c1=np.r_[0.,conditional_coupling(c[:-1],c[1:],strength)]
        for k in wins:
            z=v[KEYS+["block","window","elev_class"]].copy()
            z["independent"]=window_probability(a,a,link,k)
            z["raw"]=window_probability(p,v.q11,link,k)
            z["onset_only"]=window_probability(c,v.q11,link,k)
            z["fixed_raw"]=window_probability(p,c0,link,k)
            z["fixed_corrected"]=window_probability(c,c1,link,k)
            wins[k].append(z)
    te=pd.concat(parts,ignore_index=True)
    paths=sorted(pathlib.Path(reports).rglob("reports.csv.gz"))
    if len(paths)!=4:raise ValueError("four report shards")
    o=pd.concat([read(p) for p in paths],ignore_index=True)
    if o.duplicated(KEYS).any() or not o.fog.dropna().isin([0,1]).all() or not o[KEYS].merge(f[KEYS],on=KEYS,how="left",indicator=True)._merge.eq("both").all():raise ValueError("report identity")
    o.time=pd.to_datetime(o.time,utc=True,errors="raise")
    o=o.rename(columns={k:k+"_obs" for k in ("LATITUDE","LONGITUDE","ELEVATION")})
    # Match report geometry to planned native grid using retrieved grid centers.
    # Keep label-only unavailable scores separate; do not condition prediction
    # on visibility label availability.
    lab=f.merge(w[KEYS+["native_lat","native_lon"]],on=KEYS,how="left",validate="one_to_one").merge(o,on=KEYS,how="left",validate="one_to_one")
    dt=(lab.time-lab.slot).dt.total_seconds().abs()/60
    geo=(lab.LATITUDE-lab.LATITUDE_obs).abs().le(.03)&((lab.LONGITUDE-lab.LONGITUDE_obs+180)%360-180).abs().le(.03)&(lab.ELEVATION-lab.ELEVATION_obs).abs().le(100)
    geo &= (lab.LATITUDE_obs-lab.native_lat).abs().le(.125001)&((lab.LONGITUDE_obs-lab.native_lon+180)%360-180).abs().le(.125001)
    lab["fog"]=lab.fog.where(geo&dt.le(20))
    lab=lab.sort_values(KEYS);g=lab.groupby(["STATION","window"],sort=False)
    lab["lag1"]=g.fog.shift(1)
    delta=(lab.time-g.time.shift(1)).dt.total_seconds()/60
    lab["lag1"]=lab.lag1.where(delta.between(30,90))
    lab["known_transition"]=lab.fog.isin([0,1])&lab.lag1.isin([0,1])
    q=te.merge(lab[KEYS+["fog","lag1","known_transition"]],on=KEYS,how="left",validate="one_to_one")
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    a=q[q.fog.isin([0,1])].copy()
    report=dict(status="fresh_2017_frozen_onset_transfer",planned_stations=int(f.STATION.nunique()),planned_rows=len(f),feature_rows=len(q),feature_fraction=len(q)/len(target),labelled_rows=int(lab.fog.notna().sum()),offsets=offsets,point={},conditional={},windows={})
    contrasts=[("raw","onset_only"),("baseline","onset_only"),("smoothed","onset_only"),("static_prior","onset_only")]
    for name,z in [("all",a),("after_ge6_steps",a[a.hours_since_reset.ge(6)]),*list(a.groupby("elev_class"))]:
        report["point"][name]=assess(z,POINTS,prev,contrasts if name=="all" else ())
    for st,col,new in [(0,"q01","q01_corrected"),(1,"q11","q11")]:
        z=a[a.lag1.eq(st)].copy()
        report["conditional"][str(st)]=assess(z,list(dict.fromkeys([col,new])),offsets[col]["training_prior"],[(col,new)] if col!=new else ())
    label_windows=[]
    for _,v in lab.groupby(["STATION","window"],sort=False):
        v=v.copy()
        link=v.slot.diff().eq(pd.Timedelta(hours=1)).to_numpy()
        z=v[KEYS].copy()
        for k in wins:z["run"+str(k)]=observed_windows(v.fog,link,v.known_transition,k)
        label_windows.append(z)
    lw=pd.concat(label_windows,ignore_index=True)
    tables=[]
    for k,parts in wins.items():
        v=pd.concat(parts,ignore_index=True)
        v=v[v[RUNS].notna().all(axis=1)].copy()
        v=v.merge(lw[KEYS+["run"+str(k)]],on=KEYS,how="left",validate="one_to_one")
        v["fog"]=v["run"+str(k)]
        v["day"]=v.slot.dt.strftime("%Y-%m-%d")
        z=v[v.fog.isin([0,1])].copy()
        r={"feature_windows":len(v),"known_windows":len(z),"groups":{}}
        for name,b in [("all",z),*list(z.groupby("elev_class"))]:
            r["groups"][name]=assess(b,RUNS,prev*p11**(k-1),[("raw","onset_only"),("fixed_corrected","onset_only"),("independent","onset_only")] if name=="all" else ())
        report["windows"][str(k)]=r
        tables.append(v.assign(window_reports=k))
    q[KEYS+["window","block","elev_class","fog","lag1","hours_since_reset","q01","q01_corrected","q11",*POINTS]].to_csv(out/"predictions.csv.gz",index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/"window_predictions.csv.gz",index=False)
    report["warning"]="Fresh 2017 temporal panel, station IDs and 2-degree blocks disjoint from 2021 V0.29 and 2019 V0.45 plans. Not asserted untouched for every other project. Candidate onset-only chosen from V0.57 exploration, frozen 2021 prior offset; no 2017 parameter fit. Static prior and same-corrected-marginal fixed coupling are fixed controls. Native ERA5, incomplete routine visibility labels, overlapping windows, non-area-representative station sampling. No annual exposure or continuous fog validation. Positive Brier gain against raw is distinct from positive absolute skill."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,fields in {"plan":["prior","trainplan","out"],"labels":["root","out"],"weather":["root","out"],"evaluate":["root","weather","reports","model","out"]}.items():
        a=sub.add_parser(mode)
        for k in fields:a.add_argument("--"+k,required=True)
        if mode in ("labels","weather"):a.add_argument("--shard",type=int,required=True)
    a=vars(p.parse_args());m=a.pop("mode")
    if m=="weather":acquire_weather(**a,nshards=6,year=YEAR)
    else:globals()[m](**a)
