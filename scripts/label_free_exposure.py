"""V0.47: label-independent nominal-night exposure query.

Plan and acquire ERA5 for every scheduled metadata station/time, without reading
weather labels. Compare to a label-masked version of the SAME new predictions.
This is a station-coordinate engineering pilot, not annual or fine-grid truth.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scripts.satellite_subgrid_audit import solar_regime
from kiri.exposure_bounds import summarize_stations,summarize
KEYS=["STATION","slot"]
YEAR=2020

def query_plan(plan):
    if plan["year"]!=YEAR:raise ValueError("wrong 2020 plan")
    sites=pd.DataFrame(plan["sites"]).rename(columns={"id":"STATION","LON":"LONGITUDE","LAT":"LATITUDE","ELEV(M)":"ELEVATION"})
    sites=sites[["STATION","LONGITUDE","LATITUDE","ELEVATION"]].copy()
    if sites.STATION.duplicated().any() or not np.isfinite(sites[["LONGITUDE","LATITUDE","ELEVATION"]].to_numpy(float)).all():raise ValueError("invalid metadata")
    if not sites.LONGITUDE.between(-180,180).all() or not sites.LATITUDE.between(-90,90).all() or not sites.ELEVATION.between(-100,5000).all():raise ValueError("invalid location")
    t=pd.DatetimeIndex(pd.to_datetime(plan["schedule"],utc=True,errors="raise"))
    if len(t)!=192 or t.has_duplicates or not (t.year==YEAR).all():raise ValueError("wrong calendar")
    q=sites.merge(pd.DataFrame({"slot":t}),how="cross")
    q["nominal_illumination"]=solar_regime(q)
    q=q[q.nominal_illumination.eq("night")].copy()
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    if q.duplicated(KEYS).any():raise ValueError("duplicate plan keys")
    return q.reset_index(drop=True)

def plan(path,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    p=json.loads(pathlib.Path(path).read_text());q=query_plan(p)
    q.to_csv(out/"queries.csv.gz",index=False)
    (out/"plan.json").write_text(json.dumps(p,indent=2))
    report=dict(status="label_independent_nominal_night_query_plan",stations=len(p["sites"]),night_queries=len(q),night_times=int(q.slot.nunique()))
    print(json.dumps(report))

def surface(root,out,shard):
    # Deliberately independent of the labelled surface-route wrapper. Match its
    # exact physical predictor definitions; import optional I/O only here.
    import xarray as xr
    from kiri.terrain_thermo import es_water
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index
    from scripts.surface_thermo_benchmark import FIELDS
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(pathlib.Path(root)/"station_profile_pairs.csv.gz",dtype={"STATION":str})
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.slot.dt.year.eq(YEAR).all() or "fog" in d:raise ValueError("not a label-free query")
    d=d[d.era5_profile_ok.eq(True)].copy()
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    selected={}
    for name,aliases in FIELDS.items():
        k=[v for v in aliases if v in ds.data_vars and set(ds[v].dims)=={"time","latitude","longitude"}]
        if len(k)!=1:raise ValueError("surface field "+name)
        selected[name]=k[0];units=ds[k[0]].attrs.get("units")
        if name in ("surface_t_K","surface_td_K") and units not in ("K","kelvin"):raise ValueError("temperature units")
        if name in ("u10","v10") and units not in ("m s**-1","m s-1","m/s","m s^-1"):raise ValueError("wind units")
    glat,glon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(glat)),.25) or not np.allclose(np.diff(glon),.25):raise ValueError("native grid")
    rows=[];ledger=[]
    for ts,g in d.groupby("slot"):
        q=g.copy();rec=dict(slot=ts.isoformat(),rows=len(q),status="failed")
        try:
            iy,ix=grid_index(q.LATITUDE,q.LONGITUDE,glat,glon)
            if np.any(abs(glat[iy]-q.era5_native_lat)>1e-6) or np.any(abs((glon[ix]-q.era5_native_lon+180)%360-180)>1e-6):raise ValueError("native mismatch")
            t=np.datetime64(ts.tz_convert(None),"s")
            for name,k in selected.items():
                ar=ds[k].sel(time=t).transpose("latitude","longitude").values
                q[name]=ar[iy,ix];del ar
            q["surface_depression_K"]=q.surface_t_K-q.surface_td_K
            q["surface_rh_water"]=es_water(q.surface_td_K)/es_water(q.surface_t_K)
            q["wind10_ms"]=np.hypot(q.u10,q.v10)
            q["stability_proxy_K"]=q.era5_lowest_temperature_K-q.surface_t_K
            q["height_offset_m"]=2-q.era5_lowest_height_offset_m
            hour=(ts.hour+q.LONGITUDE/15)%24
            q["solar_hour_sin"]=np.sin(2*np.pi*hour/24);q["solar_hour_cos"]=np.cos(2*np.pi*hour/24)
            q["direct_profile"]=q.era5_lwc_at_2m.notna()
            rows.append(q);rec["status"]="ok"
        except Exception as exc:rec["error"]=repr(exc)
        ledger.append(rec);(out/"ledger.json").write_text(json.dumps(ledger,indent=2));print(json.dumps(rec),flush=True)
    if not rows:raise RuntimeError("no surface retrievals")
    q=pd.concat(rows,ignore_index=True);q.to_csv(out/"surface_queries.csv.gz",index=False)
    print(json.dumps(dict(status="label_free_surface_queries",shard=shard,rows=len(q),input_rows=len(d),times=q.slot.nunique()),allow_nan=False))
    if len(q)<.8*len(d):raise RuntimeError("insufficient surface retrieval")

def mask_scores(q,available):
    """Apply acquisition mask only, never change surviving probabilities."""
    v=q.copy()
    v["p"]=v.p.where(available)
    v["supported"]=v.supported.eq(True)&v.p.notna()
    return v

def align_labels(q,calendar):
    d=pd.read_csv(pathlib.Path(calendar)/"scheduled.csv.gz",dtype={"STATION":str},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if d.duplicated(KEYS).any() or not d.fog.dropna().isin([0,1]).all():raise ValueError("invalid station reports")
    cols=["LONGITUDE","LATITUDE","ELEVATION"]
    d=d[KEYS+cols+["fog","illumination"]].rename(columns={x:x+"_report" for x in cols})
    x=q.merge(d,on=KEYS,how="left",validate="one_to_one")
    # Match the historical point, not just the station ID. A metadata-only
    # probability may be computed even where its historical label is unknown.
    x["report_geometry_match"]=(x.LATITUDE-x.LATITUDE_report).abs().le(.001)&((x.LONGITUDE-x.LONGITUDE_report+180)%360-180).abs().le(.001)&(x.ELEVATION-x.ELEVATION_report).abs().le(10)
    x["original_label_available"]=x.fog.notna()&x.illumination.eq("night")
    x["fog"]=x.fog.where(x.original_label_available&x.report_geometry_match)
    return x

def run(planroot,queries,calendar,regional,globaltrain,trainplan,parent,support,out):
    from scripts.fresh_global_support_validation import assert_versions
    from scripts.weather_only_transfer import load,predict,REQ,SETS
    from scripts.geographic_augmentation import combine
    from scripts.environmental_support_audit import station_blocks
    from kiri.environmental_support import fit_scaler,embed,block_distances,thresholds
    import joblib
    from kiri.support_replay import check_scaler
    assert_versions()
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    parent=pathlib.Path(parent);support=pathlib.Path(support);planroot=pathlib.Path(planroot)
    p=json.loads((planroot/"plan.json").read_text())
    if p!=json.loads((pathlib.Path(calendar)/"plan.json").read_text()):raise ValueError("wrong calendar provenance")
    frame=query_plan(p)
    paths=sorted(pathlib.Path(queries).rglob("surface_queries.csv.gz"))
    if len(paths)!=4:raise ValueError("four frozen shards required")
    d=pd.concat([pd.read_csv(x,dtype={"STATION":str}) for x in paths],ignore_index=True)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    if "fog" in d or d.duplicated(KEYS).any():raise ValueError("invalid label-free feature rows")
    chk=d[KEYS+["LONGITUDE","LATITUDE","ELEVATION"]].merge(frame[KEYS+["LONGITUDE","LATITUDE","ELEVATION"]],on=KEYS,how="left",validate="one_to_one",suffixes=("","_plan"))
    for f in ("LONGITUDE","LATITUDE","ELEVATION"):
        if not np.allclose(chk[f],chk[f+"_plan"],rtol=0,atol=1e-10):raise ValueError("query geometry mismatch "+f)
    for f in set(sum(SETS.values(),[])):d[f]=pd.to_numeric(d[f],errors="coerce").replace([np.inf,-np.inf],np.nan)
    d=d.dropna(subset=REQ).copy()
    d=station_blocks(d)
    a,g=load(regional,2024),load(globaltrain,2024)
    ids={str(x["id"]) for x in json.loads(pathlib.Path(trainplan).read_text())["sites"]}
    g=g[~g.STATION.isin(ids)].copy()
    _,_,combined,_=combine(a,g);combined=station_blocks(combined)
    if set(frame.STATION)&(set(combined.STATION)|ids):raise ValueError("training station overlap")
    a=combined[combined.training_source.eq("regional")]
    old=pd.read_csv(parent/"predictions.csv.gz",dtype={"STATION":str},low_memory=False)
    old.slot=pd.to_datetime(old.slot,utc=True,errors="raise")
    old=old[old.diagnostic_panel.eq("regional_2020")&old.diagnostic_regime.eq("night")].copy()
    if len(old)!=14823 or old.duplicated(KEYS).any():raise ValueError("wrong archived predictions")
    old["old_acquired"]=True
    bundle=joblib.load(parent/"models.joblib")["models"]["night"]
    spec=json.loads((support/"summary.json").read_text())["regimes"]["night"]
    # The prediction pass receives only metadata/model features. Join labels
    # after every model score and support flag has been computed.
    report=dict(status="label_independent_sampled_exposure_not_climatology",year=YEAR,
                planned_stations=len(p["sites"]),planned_night_slots=len(frame),
                weather_supported_rows=len(d),models={})
    tables=[];row_tables=[]
    for scope,source in [("regional",a),("augmented",combined)]:
        m=scope+"_hgb";obj=bundle[m];sp=spec[scope]
        tr=source[source.nominal_illumination.eq("night")&source.split.eq("train")].dropna(subset=REQ)
        ca=source[source.nominal_illumination.eq("night")&source.split.eq("cal")].dropna(subset=REQ)
        if len(tr)!=sp["train_rows"] or len(ca)!=sp["calibration_rows"]:raise ValueError("training rows mismatch")
        params=sp["scaler"]
        print(json.dumps(dict(status="scaler_replay",scope=scope,**check_scaler(fit_scaler(tr),params))),flush=True)
        x=embed(tr,params)
        cuts=thresholds(block_distances(x,tr.support_block,embed(ca,params),ca.support_block))
        if not np.allclose([cuts[k] for k in ("q90","q95","q99")],[sp["thresholds"][k] for k in ("q90","q95","q99")],rtol=0,atol=1e-10):raise ValueError("threshold mismatch")
        replay=old.sort_values(KEYS).head(256)
        if not np.allclose(predict(obj,replay),replay["p_"+m],rtol=0,atol=1e-10):raise ValueError("frozen probability replay mismatch")
        v=d[KEYS].copy()
        v["p"]=predict(obj,d)
        v["distance"]=block_distances(x,tr.support_block,embed(d,params),d.support_block)
        v["supported"]=v.distance.le(sp["thresholds"]["q95"])
        full=frame.merge(v,on=KEYS,how="left",validate="one_to_one")
        full["supported"]=full.supported.eq(True)
        full=align_labels(full,calendar)
        orig=old[KEYS+["old_acquired","LONGITUDE","LATITUDE","ELEVATION","p_"+m]].rename(columns={f:f+"_old" for f in ("LONGITUDE","LATITUDE","ELEVATION","p_"+m)})
        full=full.merge(orig,on=KEYS,how="left",validate="one_to_one")
        oldmask=full.old_acquired.eq(True)
        same=oldmask&full.p.notna()&(full.LATITUDE-full.LATITUDE_old).abs().le(1e-7)&(full.LONGITUDE-full.LONGITUDE_old).abs().le(1e-7)&(full.ELEVATION-full.ELEVATION_old).abs().le(1e-7)
        err=(full.loc[same,"p"]-full.loc[same,"p_"+m+"_old"]).abs()
        replay_error=float(err.max()) if len(err) else None
        # Exact-geometry same features should reproduce the old model.
        # Report rather than silently overwrite if archive revisions differ.
        rr=dict(old_acquisition_rows=int(oldmask.sum()),report_geometry_matching_labels=int(full.fog.notna().sum()),
            geometry_exact_replay_rows=int(same.sum()),exact_geometry_probability_max_abs_delta=replay_error,
            exact_geometry_replay_matches=bool(len(err) and replay_error<=1e-8),
            new_model_rows_without_prior_acquisition=int((full.p.notna()&~oldmask).sum()),
            new_supported_rows_without_prior_acquisition=int((full.supported&~oldmask).sum()),denominators={})
        for name,q in [("all_planned_label_independent",full),("same_predictions_masked_to_old_acquisition",mask_scores(full,oldmask))]:
            s=summarize_stations(q)
            rr["denominators"][name]=summarize(s)
            tables.append(s.assign(model=m,denominator=name))
        report["models"][m]=rr
        row_tables.append(full[KEYS+["p","distance","supported","fog","old_acquired","report_geometry_match"]].assign(model=m))
    pd.concat(tables,ignore_index=True).to_csv(out/"station_exposure.csv.gz",index=False)
    pd.concat(row_tables,ignore_index=True).to_csv(out/"query_predictions.csv.gz",index=False)
    report["warning"]="2020 reused station metadata and already inspected labels, no new independent model validation. Labels are joined after prediction and only where historical report geometry is close. Same new probabilities are compared with/without the old acquisition mask, isolating the design missingness effect rather than conflating it with different station coordinates. Missingness bounds conditional on supported scores, not true fog intervals. No annual hours, no spatial atmospheric resolution or ecology release."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    a=sub.add_parser("plan");a.add_argument("--plan",required=True);a.add_argument("--out",required=True)
    b=sub.add_parser("surface");b.add_argument("--root",required=True);b.add_argument("--out",required=True);b.add_argument("--shard",type=int,required=True)
    c=sub.add_parser("audit")
    for k in ("planroot","queries","calendar","regional","globaltrain","trainplan","parent","support","out"):c.add_argument("--"+k,required=True)
    a=p.parse_args()
    if a.mode=="plan":plan(a.plan,a.out)
    elif a.mode=="surface":surface(a.root,a.out,a.shard)
    else:run(a.planroot,a.queries,a.calendar,a.regional,a.globaltrain,a.trainplan,a.parent,a.support,a.out)
