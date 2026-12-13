"""V0.53: test temporal fog structure using ERA5 alone.

Acquire coarse native 2m/10m fields on an outcome-blind contiguous calendar.
No station thermodynamic observation enters model features. Prior fog labels
are joined only for fitting/evaluation, never for label-free propagation.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from kiri.era5_transition_calendar import calendar,planned_queries,add_lag_features,KEYS,YEAR
from scripts.satellite_station_panel import heldout
from scripts.fog_transition_benchmark import FS,REQ,assess
from scripts.weather_only_transfer import fit,predict
from scripts.external_profile_benchmark import counts,enough,paired_delta
from scripts.weather_calibrate import metrics
from kiri.fog_transition import propagate
from kiri.fog_run_probability import coupling_strength,conditional_coupling,smooth,window_probability,observed_windows

def read(path,year=YEAR):
    q=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    if q.duplicated(KEYS).any() or not q.slot.dt.year.eq(year).all():raise ValueError("invalid station-time")
    return q
def plan(root,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(pathlib.Path(root)/"station_plan.csv",dtype={"id":str})
    if len(d)!=240 or not d.heldout_block.eq(d.block.map(heldout)).all():raise ValueError("wrong frozen station plan")
    q=planned_queries(d);q.to_csv(out/"queries.csv.gz",index=False)
    print(json.dumps(dict(status="outcome_blind_era5_transition_plan",stations=len(d),hours=int(q.slot.nunique()),
         windows=int(q.window.nunique()),rows=len(q),roles={k:dict(rows=len(v),stations=int(v.STATION.nunique()),hours=int(v.slot.nunique())) for k,v in q.groupby("role")}),allow_nan=False))

def acquire(root,out,shard,nshards,year=YEAR):
    import xarray as xr
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index
    from scripts.surface_thermo_benchmark import FIELDS
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=read(pathlib.Path(root)/"queries.csv.gz",year=year)
    if "fog" in q or not 0<=shard<nshards:raise ValueError("query must be label-free")
    slots=sorted(q.slot.unique())[shard::nshards]
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    names={}
    for name,aliases in FIELDS.items():
        a=[x for x in aliases if x in ds.data_vars and set(ds[x].dims)=={"time","latitude","longitude"}]
        if len(a)!=1:raise ValueError("surface variable "+name)
        units=ds[a[0]].attrs.get("units")
        if name in ("surface_t_K","surface_td_K") and units not in ("K","kelvin"):raise ValueError("temperature unit")
        if name in ("u10","v10") and units not in ("m s**-1","m s-1","m/s","m s^-1"):raise ValueError("wind unit")
        names[name]=a[0]
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("native grid")
    rows=[];ledger=[]
    for ts in slots:
        d=q[q.slot.eq(ts)].copy();r=dict(slot=pd.Timestamp(ts).isoformat(),rows=len(d),status="failed")
        try:
            iy,ix=grid_index(d.LATITUDE,d.LONGITUDE,glat,glon)
            stamp=np.datetime64(pd.Timestamp(ts).tz_convert(None),"s")
            for name,var in names.items():
                a=ds[var].sel(time=stamp).transpose("latitude","longitude").values
                d[name]=a[iy,ix];del a
            d["native_lat"]=glat[iy];d["native_lon"]=glon[ix]
            d["t_K"]=d.surface_t_K;d["td_K"]=d.surface_td_K
            d["depression_K"]=d.t_K-d.td_K;d["wind_ms"]=np.hypot(d.u10,d.v10)
            bad=~np.isfinite(d[["t_K","td_K","wind_ms"]]).all(axis=1)|d.t_K.lt(180)|d.t_K.gt(340)|d.td_K.lt(150)|d.td_K.gt(d.t_K+.5)|d.wind_ms.gt(100)
            d.loc[bad,["t_K","td_K","depression_K","wind_ms"]]=np.nan
            rows.append(d[KEYS+["native_lat","native_lon","t_K","td_K","depression_K","wind_ms"]])
            r.update(status="ok",finite_rows=int((~bad).sum()))
        except Exception as e:r["error"]=repr(e)
        ledger.append(r)
        (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
        print(json.dumps(r),flush=True)
    if not rows:raise RuntimeError("no ERA5 retrieval")
    d=pd.concat(rows,ignore_index=True);d.to_csv(out/"weather.csv.gz",index=False)
    r=dict(status="label_free_hourly_era5_surface",shard=shard,times=len(slots),successful_times=sum(x["status"]=="ok" for x in ledger),rows=len(d))
    print(json.dumps(r))
    if r["successful_times"]<.8*len(slots):raise RuntimeError("insufficient hourly weather coverage")

def evaluate(root,weather,obs,out,nshards,*,export_models=False):
    from kiri.fog_run_probability import conditional_coupling
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    frame=read(pathlib.Path(root)/"queries.csv.gz")
    c=calendar()
    check=frame[["slot","window","role","hour_in_window"]].drop_duplicates().merge(c,on="slot",validate="one_to_one",suffixes=("","_plan"))
    if len(check)!=1440 or any(not check[f].eq(check[f+"_plan"]).all() for f in ("window","role","hour_in_window")):raise ValueError("calendar changed")
    if "fog" in frame or not frame.heldout_block.eq(frame.block.map(heldout)).all():raise ValueError("plan provenance")
    wpaths=sorted(pathlib.Path(weather).rglob("weather.csv.gz"))
    if len(wpaths)!=nshards:raise ValueError("weather shards missing")
    w=pd.concat([read(p) for p in wpaths],ignore_index=True)
    if w.duplicated(KEYS).any() or "fog" in w:raise ValueError("invalid weather")
    valid=w[KEYS].merge(frame[KEYS],on=KEYS,how="left",indicator=True,validate="one_to_one")
    if not valid._merge.eq("both").all():raise ValueError("unplanned weather")
    d=frame.merge(w,on=KEYS,how="left",validate="one_to_one")
    d=add_lag_features(d)
    d["feature_ok"]=d[REQ+["wind_ms_lag1"]].notna().all(axis=1)&d.hour_in_window.ge(3)
    # All features computed before reading actual observation labels.
    paths=sorted(pathlib.Path(obs).rglob("hourly.csv.gz"))
    if len(paths)!=4:raise ValueError("wrong observation shards")
    use=KEYS+["time","fog","LATITUDE","LONGITUDE","ELEVATION"]
    o=pd.concat([pd.read_csv(p,usecols=use,dtype={"STATION":str},low_memory=False) for p in paths],ignore_index=True)
    for k in ("slot","time"):o[k]=pd.to_datetime(o[k],utc=True,errors="raise")
    if o.duplicated(KEYS).any() or not o.slot.dt.year.eq(YEAR).all() or int(o.fog.notna().sum())!=1152639 or not o.fog.dropna().isin([0,1]).all():raise ValueError("wrong archived label panel")
    o=o.rename(columns={k:k+"_obs" for k in ("LATITUDE","LONGITUDE","ELEVATION")})
    d=d.merge(o,on=KEYS,how="left",validate="one_to_one")
    geom=(d.LATITUDE-d.LATITUDE_obs).abs().le(.03)&((d.LONGITUDE-d.LONGITUDE_obs+180)%360-180).abs().le(.03)&(d.ELEVATION-d.ELEVATION_obs).abs().le(100)
    # Confirm that actual report geometry belongs to the same model column
    # under a conservative nearest-cell test (tie boundaries excluded).
    geom &= (d.LATITUDE_obs-d.native_lat).abs().lt(.125001)&((d.LONGITUDE_obs-d.native_lon+180)%360-180).abs().lt(.125001)
    dt=(d.time-d.slot).dt.total_seconds().abs()/60
    d["fog"]=d.fog.where(geom&dt.le(20))
    d=d.sort_values(KEYS)
    g=d.groupby(["STATION","window"],sort=False)
    d["fog_lag1"]=g.fog.shift(1)
    lag=(d.time-g.time.shift(1)).dt.total_seconds()/60
    d["known_transition"]=d.fog.isin([0,1])&d.fog_lag1.isin([0,1])&lag.between(30,90)&d.hour_in_window.ge(1)
    d["day"]=d.slot.dt.strftime("%Y-%m-%d")
    q=d[d.feature_ok].copy()
    tr=q[q.role.eq("train")&q.known_transition];ca=q[q.role.eq("cal")&q.known_transition]
    te=q[q.role.eq("test")].sort_values(KEYS).copy()
    if set(tr.STATION)&set(te.STATION) or set(ca.STATION)&set(te.STATION) or set(tr.day)&set(ca.day) or set(tr.day)&set(te.day) or set(ca.day)&set(te.day):raise ValueError("role leakage")
    report=dict(status="blocked_support",source_run=48977944829,planned_rows=len(frame),retrieved_rows=len(w),
        eligible_rows=len(q),train=counts(tr),cal=counts(ca),test_feature_rows=len(te),roles={},transition_fit_roles={})
    for role,v in d.groupby("role"):
        target=v[v.hour_in_window.ge(3)]
        report["roles"][role]=dict(planned_target_rows=len(target),feature_rows=int(target.feature_ok.sum()),
          feature_fraction=float(target.feature_ok.mean()),known_labels=counts(target[target.fog.isin([0,1])]))
    ok=enough(tr,30) and enough(ca,15) and all(v["feature_fraction"]>=.8 for v in report["roles"].values())
    for state in (0,1):
        a=tr[tr.fog_lag1.eq(state)];b=ca[ca.fog_lag1.eq(state)]
        report["transition_fit_roles"][str(state)]=dict(train=counts(a),cal=counts(b))
        ok &= enough(a,30) and enough(b,15)
    if not ok or not len(te):
        (out/"summary.json").write_text(json.dumps(report,indent=2));print(json.dumps(report));return
    base=fit(tr,ca,FS)
    transitions=[fit(tr[tr.fog_lag1.eq(i)],ca[ca.fog_lag1.eq(i)],FS) for i in (0,1)]
    prev=float(tr.fog.mean());p11=float(tr[tr.fog_lag1.eq(1)].fog.mean())
    strength=coupling_strength(len(tr),int(tr.fog_lag1.sum()),int(tr.fog.sum()),int(tr.loc[tr.fog_lag1.eq(1),"fog"].sum()))
    report.update(status="evaluated_era5_only_reused_2021_calendar",training_prevalence=prev,fixed_coupling_strength=strength,training_persistence=p11)
    te["baseline"]=predict(base,te);te["q01"]=predict(transitions[0],te);te["q11"]=predict(transitions[1],te)
    pieces=[];wins={k:[] for k in (2,3,6)}
    for _,v in te.groupby("STATION",sort=False):
        v=v.copy()
        link=(v.slot.diff().eq(pd.Timedelta(hours=1))&v.window.eq(v.window.shift())).to_numpy()
        v["recursive"],v["hours_since_reset"]=propagate(v.q01,v.q11,v.baseline,link)
        v["smoothed"]=smooth(v.baseline,link,strength)
        v["observed_state"]=np.where(v.known_transition,np.where(v.fog_lag1.eq(1),v.q11,v.q01),np.nan)
        pieces.append(v)
        b0=v.baseline.to_numpy();b1=v.recursive.to_numpy()
        fixed=np.r_[0.,conditional_coupling(b1[:-1],b1[1:],strength)]
        for k in wins:
            z=v[KEYS+["block","day","window"]].copy()
            z["fog"]=observed_windows(v.fog,link,v.known_transition,k)
            z["independent"]=window_probability(b0,b0,link,k)
            z["fixed"]=window_probability(b1,fixed,link,k)
            z["dynamic"]=window_probability(b1,v.q11,link,k)
            wins[k].append(z)
    te=pd.concat(pieces,ignore_index=True)
    def score(v,names,reference,contrasts):
        r=dict(counts=counts(v),gate=enough(v,30),models={},paired={})
        if not r["gate"]:return r
        for m in names:r["models"][m]=assess(v,m,reference)
        for a,b in contrasts:r["paired"][a+"__"+b]={k:paired_delta(v,a,b,k) for k in ("day","STATION","block")}
        return r
    labelled=te[te.fog.isin([0,1])];common=te[te.known_transition]
    names=["baseline","smoothed","recursive"]
    pairs=[("baseline","smoothed"),("baseline","recursive"),("smoothed","recursive")]
    report["point"]={"all_labelled":score(labelled,names,prev,pairs),
        "after_ge6_steps":score(labelled[labelled.hours_since_reset.ge(6)],names,prev,pairs),
        "known_transitions":score(common,names+["observed_state"],prev,pairs+[("baseline","observed_state")])}
    report["windows"]={};tables=[]
    for k,parts in wins.items():
        v=pd.concat(parts,ignore_index=True)
        ok=v[["independent","fixed","dynamic"]].notna().all(axis=1)
        if (v.fog.notna()&~ok).any():raise ValueError("known window without score")
        z=v[ok&v.fog.isin([0,1])].copy()
        r=score(z,["independent","fixed","dynamic"],prev*p11**(k-1),[("independent","dynamic"),("fixed","dynamic")])
        r["feature_windows"]=int(ok.sum());r["known_window_fraction"]=len(z)/int(ok.sum()) if ok.any() else None
        report["windows"][str(k)]=r;tables.append(z.assign(window_reports=k))
    te[KEYS+["window","block","day","fog","fog_lag1","known_transition","baseline","q01","q11","smoothed","recursive","observed_state","hours_since_reset"]].to_csv(out/"test_predictions.csv.gz",index=False)
    pd.concat(tables,ignore_index=True).to_csv(out/"window_predictions.csv.gz",index=False)
    if export_models:
        import joblib
        joblib.dump(dict(status="2021_replayed_era5_transition_models",base=base,
            transitions=transitions,features=FS,reference=prev,training_persistence=p11,
            coupling_strength=strength),out/"transition_models.joblib")
    report["warning"]="2021 reused hourly visibility labels and blocks; no untouched global/year confirmation. Native .25 degree ERA5 only, reanalysis not operational forecast, station elevations/geometry metadata. No station-observed meteorology features; previous fog used only for fitting transition classes or explicit observed-state comparator. Known transition selection and 48h windows affect population; no annual hours. Joint k-report probabilities use sequential weather, not advance k-hour prediction. No fine-scale or ecology map release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact=lambda r:dict(counts=r["counts"],gate=r["gate"],models={m:v["metrics"] for m,v in r["models"].items()},paired=r["paired"])
    print(json.dumps(dict(status=report["status"],roles=report["roles"],transition_fit_roles=report["transition_fit_roles"],
      point={k:compact(v) for k,v in report["point"].items()},windows={k:compact(v) for k,v in report["windows"].items()}),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan")
    for k in ("root","out"):a.add_argument("--"+k,required=True)
    b=sub.add_parser("acquire")
    for k in ("root","out"):b.add_argument("--"+k,required=True)
    b.add_argument("--shard",type=int,required=True);b.add_argument("--nshards",type=int,default=6)
    c=sub.add_parser("evaluate")
    for k in ("root","weather","obs","out"):c.add_argument("--"+k,required=True)
    c.add_argument("--nshards",type=int,default=6)
    a=p.parse_args()
    if a.mode=="plan":plan(a.root,a.out)
    elif a.mode=="acquire":acquire(a.root,a.out,a.shard,a.nshards)
    else:evaluate(a.root,a.weather,a.obs,a.out,a.nshards)
