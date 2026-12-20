"""V0.60: frozen point-height models, new 2018 observations and full planned night frame.

Weather acquisition uses geometry only, and the same native atmospheric fields
for actual report locations and fixed metadata locations. No local extrapolation.
"""
import argparse,json,pathlib,traceback
import numpy as np
import pandas as pd
import joblib
from kiri.extended_contact import POINT
from kiri.mountain_height_support import bracket
from kiri.extended_profile import LEVELS36,A36,B36,physics36
from kiri.profile_features import relative_humidity_water
from kiri.era5_physics import physics
from kiri.transfer_decomposition import auc_parts
from kiri.probability_diagnostics import calibration_diagnostics
from scripts.fresh_mountain_calendar import schedule,exclude
from scripts.fresh_global_calendar import blocks
from scripts.satellite_subgrid_audit import solar_regime
from scripts.weather_only_transfer import predict
from scripts.weather_calibrate import metrics
from scripts.external_profile_benchmark import counts,enough,paired_delta
KEYS=["STATION","slot"]
QKEYS=KEYS+["query_kind"]
GEOM=["LATITUDE","LONGITUDE","ELEVATION"]
YEAR=2018

def read(path,keys=KEYS):
    q=pd.read_csv(path,dtype={"STATION":str},low_memory=False)
    q.slot=pd.to_datetime(q.slot,utc=True,errors="raise")
    if q.duplicated(keys).any():raise ValueError("duplicate rows "+str(path))
    return q

def request_frame(panel):
    p=json.loads((pathlib.Path(panel)/"plan.json").read_text())
    if p["year"]!=YEAR or p["model_run"]!=49057253506 or p["model_artifact"]!=16652865047 or len(p["sites"])!=243:raise ValueError("wrong frozen panel")
    if not pd.DatetimeIndex(pd.to_datetime(p["schedule"],utc=True)).equals(schedule()):raise ValueError("calendar changed")
    sites=pd.DataFrame(p["sites"]).rename(columns={"id":"STATION","LAT":"LATITUDE","LON":"LONGITUDE","ELEV(M)":"ELEVATION"})
    if sites.STATION.duplicated().any() or sites.block.duplicated().any():raise ValueError("site identity")
    f=sites[["STATION",*GEOM,"block","zone"]].merge(pd.DataFrame({"slot":schedule()}),how="cross")
    if len(f)!=93312:raise ValueError("metadata denominator")
    f=f[solar_regime(f)=="night"].copy();f["query_kind"]="metadata"
    # Use *all* actual available reports at nominal night, not just known fog
    # labels. Only geometry, station, date and block enter the acquisition file.
    cols=KEYS+GEOM+["block","zone","illumination"]
    o=pd.read_csv(pathlib.Path(panel)/"scheduled.csv.gz",usecols=cols,dtype={"STATION":str},low_memory=False)
    o.slot=pd.to_datetime(o.slot,utc=True,errors="raise")
    if len(o)!=61328 or o.duplicated(KEYS).any() or set(o.STATION)-set(sites.STATION) or not o.slot.isin(schedule()).all():raise ValueError("report geometry identity")
    if not np.array_equal(solar_regime(o),o.illumination.to_numpy()):raise ValueError("illumination replay")
    o=o[o.illumination.eq("night")].drop(columns="illumination").copy();o["query_kind"]="report"
    q=pd.concat([f,o],ignore_index=True)
    if q.duplicated(QKEYS).any() or "fog" in q or not np.isfinite(q[GEOM].to_numpy(float)).all():raise ValueError("invalid queries")
    return q

def plan(panel,regional,globaltrain,prior,plans,out):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    ids,banned=exclude(regional,globaltrain,prior,plans)
    q=request_frame(panel)
    if set(q.STATION)&ids or set(blocks(q.LONGITUDE,q.LATITUDE))&banned:raise ValueError("prior geography overlap")
    q.to_csv(out/"queries.csv.gz",index=False)
    r=dict(status="label_blind_fresh_2018_height_queries",rows=len(q),slots=int(q.slot.nunique()),
        kinds={k:dict(rows=len(v),sites=int(v.STATION.nunique())) for k,v in q.groupby("query_kind")})
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))

def acquire(root,out,shard,nshards=8):
    import xarray as xr
    from scripts.era5_model_levels import URI,ALIASES
    from scripts.era5_physical_field import SURFACE
    from scripts.era5_station_profiles import grid_index,NEEDED
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    q=read(pathlib.Path(root)/"queries.csv.gz",QKEYS)
    if "fog" in q or not q.slot.dt.year.eq(YEAR).all() or not 0<=shard<nshards:raise ValueError("request identity")
    slots=sorted(q.slot.unique())[shard::nshards];q=q[q.slot.isin(slots)]
    ds=xr.open_zarr(URI,chunks=None,storage_options={"token":"anon"})
    surf=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    if not np.allclose(abs(np.diff(lat)),.25) or not np.allclose(np.diff(lon),.25):raise ValueError("native grid")
    fields={}
    for k in NEEDED:
        names=[v for v in ALIASES[k] if v in ds and {"time","hybrid","latitude","longitude"}<=set(ds[v].dims)]
        if len(names)!=1:raise ValueError("field "+k)
        fields[k]=names[0]
    if ds[fields["geopotential_m2_s2"]].attrs.get("units") not in ("m**2 s**-2","m^2 s^-2","m2 s-2"):raise ValueError("height units")
    spnames=[k for k in ("surface_pressure","sp") if k in surf]
    if len(spnames)!=1 or surf[spnames[0]].attrs.get("units") not in ("Pa","pa"):raise ValueError("pressure units")
    rows=[];ledger=[]
    for ts,g in q.groupby("slot"):
        g=g.copy().reset_index(drop=True);r=dict(slot=ts.isoformat(),rows=len(g),status="failed")
        try:
            iy,ix=grid_index(g.LATITUDE,g.LONGITUDE,lat,lon)
            pairs=np.column_stack([iy,ix]);cells,inv=np.unique(pairs,axis=0,return_inverse=True)
            ys,xs=cells.T
            t=np.datetime64(ts.tz_convert(None),"s");z={}
            for k,v in fields.items():
                a=ds[v].sel(time=t,hybrid=LEVELS36).transpose("hybrid","latitude","longitude").values
                z[k]=a[:,ys,xs].copy();del a
            a=surf[spnames[0]].sel(time=t,latitude=lat,longitude=lon).transpose("latitude","longitude").values
            sp=a[ys,xs].copy();del a
            p36=physics36(sp,*[z[k] for k in NEEDED[:5]])
            p18=physics(sp,*[z[k][-18:] for k in NEEDED[:5]])
            ph=A36[:,None]+B36[:,None]*sp[None,:]
            rh=relative_humidity_water((ph[1:]+ph[:-1])/2,z["temperature_K"],z["specific_humidity_kg_kg"])
            rh18=relative_humidity_water(p18["pressure_pa"],z["temperature_K"][-18:],z["specific_humidity_kg_kg"][-18:])
            cov=z["total_cloud_fraction"];cov=np.where((cov>=0)&(cov<=1),cov,np.nan)
            # Retain original lower-level definitions. Numerical overlap is
            # verified before any old/new point score is compared.
            rec=[]
            for n,j in enumerate(inv):
                h36=p36["height_gpm"][:,j];h18=p18["height_gpm"][:,j]
                ground=float(p36["approx_model_ground_gpm"][j]);target=float(g.ELEVATION.iloc[n]+2.)
                a18,g18,v18=bracket(h18[::-1],np.stack([rh18[:,j],cov[-18:,j],p18["gridmean_lwc_g_m3"][:,j]])[:,::-1],target,ground)
                a36,g36,v36=bracket(h36[::-1],np.stack([rh[:,j],cov[:,j],p36["gridmean_lwc_g_m3"][:,j]])[:,::-1],target,ground)
                if a18=="direct_bracket" and (a36!="direct_bracket" or not np.allclose(v18,v36,rtol=1e-7,atol=1e-8)):
                    raise ValueError("lower/extended point overlap mismatch")
                if a18 in ("below_model_ground","below_lowest_center") and a36=="direct_bracket":raise ValueError("impossible below-center recovery")
                v=v18 if a18=="direct_bracket" else v36
                rec.append(dict(reason18=a18,reason36=a36,gap36_m=g36,model_ground_gpm=ground,
                    lowest_center_gpm=h36[-1],highest18_gpm=h18[0],highest36_gpm=h36[0],
                    native_lat=float(lat[iy[n]]),native_lon=float(lon[ix[n]]),
                    **{k:float(x) for k,x in zip(POINT,v)}))
            v=pd.concat([g[QKEYS+GEOM],pd.DataFrame(rec)],axis=1)
            rows.append(v);r.update(status="ok",direct18=int(v.reason18.eq("direct_bracket").sum()),direct36=int(v.reason36.eq("direct_bracket").sum()))
        except Exception as e:r.update(error=repr(e),traceback=traceback.format_exc())
        ledger.append(r);(out/"ledger.json").write_text(json.dumps(ledger,indent=2))
        print(json.dumps({k:v for k,v in r.items() if k!="traceback"}),flush=True)
    if not rows:raise RuntimeError("no actual ERA5 acquisition")
    v=pd.concat(rows,ignore_index=True);v.to_csv(out/"height_queries.csv.gz",index=False)
    r=dict(status="fresh_2018_native_height_fields",shard=shard,planned=len(q),acquired=len(v),slots=len(ledger),success=sum(x["status"]=="ok" for x in ledger))
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r))
    if len(v)<.8*len(q) or r["success"]<.8*len(ledger):raise RuntimeError("acquisition gate")

def classify(q):
    q=q.copy()
    q["reason18"]=q.reason18.fillna("acquisition_missing")
    q["reason36"]=q.reason36.fillna("acquisition_missing")
    q["point_source"]=np.select([q.reason18.eq("direct_bracket"),q.reason36.eq("direct_bracket")],
        ["original_lower18","recovered_upper36"],default="unresolved")
    ok=q.point_source.ne("unresolved")
    if not np.isfinite(q.loc[ok,POINT].to_numpy(float)).all():raise ValueError("supported field missing")
    if not q.loc[ok,"point_cloud_fraction"].between(0,1).all() or q.loc[ok,"point_lwc_g_m3"].lt(0).any():raise ValueError("physical domain")
    q.loc[~ok,POINT]=np.nan
    q["day"]=q.slot.dt.strftime("%Y-%m-%d")
    q["elevation_band"]=np.select([q.ELEVATION.ge(1500),q.ELEVATION.ge(500)],["high1500","mid500"],default="low500")
    return q

def physical_rank(q):
    r={}
    for k in POINT:
        v=q.copy();v["_rank"]=v[k]/(1+v[k])
        r[k]=auc_parts(v,"_rank","STATION")
    return r

def evaluate_group(q,prev,contact_prev):
    v=q[q.point_source.ne("unresolved")].copy()
    r=dict(counts=counts(q),support=counts(v),coverage=len(v)/len(q) if len(q) else None,
        positive_coverage=float(v.fog.sum()/q.fog.sum()) if q.fog.sum() else None,
        reasons={str(k):int(n) for k,n in q.reason36.value_counts().items()},
        recovered=counts(v[v.point_source.eq("recovered_upper36")]),gate=enough(v,30),models={},paired={})
    if not len(v):return r
    r["physical_ranking"]=physical_rank(v)
    for col in ("p_hgb","p_logistic"):
        r["models"][col]=dict(metrics=metrics(v.fog,v[col],prev),contact_reference_metrics=metrics(v.fog,v[col],contact_prev),
            ranking=auc_parts(v,col,"STATION"),calibration=calibration_diagnostics(v.fog,v[col]))
    if r["gate"]:r["paired"]["hgb__logistic"]={g:paired_delta(v,"p_hgb","p_logistic",g) for g in ("day","STATION","block")}
    old=v[v.point_source.eq("original_lower18")].copy()
    r["lower18_common"]={"counts":counts(old),"gate":enough(old,30),"models":{}}
    if len(old):
        for col in ("p_old_core","p_hgb","p_logistic"):
            r["lower18_common"]["models"][col]=dict(metrics=metrics(old.fog,old[col],prev),ranking=auc_parts(old,col,"STATION"))
        if enough(old,30):
            r["lower18_common"]["paired"]={k:{g:paired_delta(old,"p_old_core",k,g) for g in ("day","STATION","block")} for k in ("p_hgb","p_logistic")}
    return r

def evaluate(panel,root,pairs,models,oldmodels,parent,out,nshards=8):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    panel=pathlib.Path(panel);models=pathlib.Path(models);oldmodels=pathlib.Path(oldmodels)
    f=request_frame(panel);q=read(pathlib.Path(root)/"queries.csv.gz",QKEYS)
    ck=f[QKEYS+GEOM].merge(q[QKEYS+GEOM],on=QKEYS,validate="one_to_one",suffixes=("","_q"))
    if len(ck)!=len(f) or len(q)!=len(f) or any(not np.allclose(ck[k],ck[k+"_q"],atol=1e-9,rtol=0) for k in GEOM):raise ValueError("request frame changed")
    paths=sorted(pathlib.Path(pairs).rglob("height_queries.csv.gz"))
    if len(paths)!=nshards:raise ValueError("missing shards")
    a=pd.concat([read(p,QKEYS) for p in paths],ignore_index=True)
    if a.duplicated(QKEYS).any() or "fog" in a:raise ValueError("bad weather keys")
    chk=a[QKEYS+GEOM].merge(q[QKEYS+GEOM],on=QKEYS,how="left",validate="one_to_one",suffixes=("","_p"))
    if any(not np.allclose(chk[k],chk[k+"_p"],atol=1e-9,rtol=0) for k in GEOM):raise ValueError("acquisition geometry drift")
    d=classify(q.merge(a.drop(columns=GEOM),on=QKEYS,how="left",validate="one_to_one"))
    bundle=joblib.load(models/"point_models.joblib")
    old=joblib.load(oldmodels/"route_experts.joblib")["models"]["height_bracketed"]["contact_core"]
    if bundle["status"]!="exploratory_point_height_models" or bundle["features"]!=POINT:raise ValueError("wrong frozen model")
    # Check original predictions on 2019 archive before evaluating any new labels.
    replay=read(models/"predictions.csv.gz")
    v=replay[replay.point_source.ne("unresolved")].copy()
    if len(v)!=3150 or int(v.fog.sum())!=127:raise ValueError("wrong archived model replay")
    for name in ("hgb","logistic"):
        if not np.allclose(predict(bundle["models"][name],v),v["p_new_"+name],atol=1e-10,rtol=0):raise ValueError("frozen probability mismatch")
    from kiri.height_routes import AT_HEIGHT
    lower=v[v.point_source.eq("original_lower18")].copy()
    if not np.allclose(predict(old,lower),lower.p_contact_core,rtol=0,atol=1e-10):raise ValueError("old core replay")
    summary=json.loads((pathlib.Path(parent)/"summary.json").read_text())
    prev=float(summary["regimes"]["night"]["reference_train_prevalence"])
    tr=read(models/"training_support.csv.gz")
    tr=tr[tr.split.eq("train")&tr.point_source.ne("unresolved")]
    if (len(tr),int(tr.fog.sum()))!=(2977,75):raise ValueError("training reference drift")
    contact_prev=float(tr.fog.mean())
    if set(d.STATION)&set(tr.STATION):raise ValueError("training site overlap")
    mask=d.point_source.ne("unresolved")
    for name in ("hgb","logistic"):
        d["p_"+name]=np.nan
        d.loc[mask,"p_"+name]=predict(bundle["models"][name],d.loc[mask])
    d["p_old_core"]=np.nan
    lo=d.point_source.eq("original_lower18")
    w=d.loc[lo].copy()
    for x,y in zip(AT_HEIGHT,POINT):w[x]=w[y]
    d.loc[lo,"p_old_core"]=predict(old,w)
    # Label-free scores are produced for the entire planned metadata frame,
    # plus available report geometries; labels are only read at this point.
    labels=read(panel/"labelled.csv.gz")
    labels=labels[labels.illumination.eq("night")].copy()
    if len(labels)!=19352 or int(labels.fog.sum())!=338 or not labels.fog.isin([0,1]).all():raise ValueError("label parent drift")
    te=d[d.query_kind.eq("report")].merge(labels[KEYS+GEOM+["fog","weather_code_available"]],on=KEYS,how="inner",validate="one_to_one",suffixes=("","_obs"))
    if len(te)!=len(labels) or any(not np.allclose(te[k],te[k+"_obs"],atol=1e-9,rtol=0) for k in GEOM):raise ValueError("actual report geometry replay")
    high=te[te.ELEVATION.ge(1500)]
    if len(high)!=7505 or int(high.fog.sum())!=209:raise ValueError("high elevation denominator")
    md=d[d.query_kind.eq("metadata")].copy()
    exposure=[]
    for sid,g in md.groupby("STATION"):
        r=dict(STATION=sid,planned=len(g),elevation=float(g.ELEVATION.iloc[0]),supported=int(g.p_hgb.notna().sum()))
        for name in ("hgb","logistic"):
            p=g["p_"+name];s=float(p.sum());n=int(p.notna().sum())
            r.update({name+"_conditional_mean":float(p.mean()) if n else None,name+"_lower":s/len(g),name+"_upper":(s+len(g)-n)/len(g)})
        exposure.append(r)
    e=pd.DataFrame(exposure)
    report=dict(status="frozen_2018_mountain_point_validation",model_source=49057253506,label_source=49058628314,
        frozen_replay_rows=len(v),reference_training_prevalence=prev,contact_train_prevalence=contact_prev,
        acquisition={k:dict(planned=len(g),acquired=int(g.reason36.ne("acquisition_missing").sum())) for k,g in d.groupby("query_kind")},
        groups={},metadata_exposure=dict(sites=len(e),planned_night=len(md),supported_night=int(md.p_hgb.notna().sum()),
           sites_with_no_support=int(e.supported.eq(0).sum()),median_missing_interval_width=float((e.hgb_upper-e.hgb_lower).median())))
    for k,g in [("all",te),("high1500",high),("mid500",te[te.elevation_band.eq("mid500")]),("low500",te[te.elevation_band.eq("low500")]),
            ("recovered_upper36",te[te.point_source.eq("recovered_upper36")]),("explicit_code_high1500",high[high.weather_code_available.eq(True)])]:
        report["groups"][k]=evaluate_group(g,prev,contact_prev)
    d.to_csv(out/"all_height_scores.csv.gz",index=False);te.to_csv(out/"report_validation.csv.gz",index=False);e.to_csv(out/"metadata_exposure.csv.gz",index=False)
    report["warning"]="Fresh 2018 labels and disjoint specified prior geography; no fitting to 2018. Primary high1500 night direct support, retain all denominator and positive coverage. HGB/logistic point scores only at physical brackets; old core only original lower18 common rows. Conditional subset skill is not full coverage. Metadata bounds quantify missing-score range on sampled night slots only, not confidence intervals or annual rates. Native coarse atmospheric grid and approximate elevation datum, not canopy/90m truth."
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    compact={k:dict(counts=v["counts"],support=v["support"],coverage=v["coverage"],positive_coverage=v["positive_coverage"],recovered=v["recovered"],gate=v["gate"],reasons=v["reasons"],models={m:dict(metrics=x["metrics"],ranking=x["ranking"]) for m,x in v["models"].items()},physical=v.get("physical_ranking"),lower18_common=v.get("lower18_common"),paired=v["paired"]) for k,v in report["groups"].items()}
    print(json.dumps(dict(status=report["status"],acquisition=report["acquisition"],metadata_exposure=report["metadata_exposure"],groups=compact),allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for m,fields in [("plan",["panel","regional","globaltrain","prior","plans","out"]),("acquire",["root","out"]),("evaluate",["panel","root","pairs","models","oldmodels","parent","out"])]:
        a=sub.add_parser(m)
        for k in fields:a.add_argument("--"+k,required=True)
        if m=="acquire":a.add_argument("--shard",required=True,type=int)
    a=vars(p.parse_args());m=a.pop("mode");globals()[m](**a)
