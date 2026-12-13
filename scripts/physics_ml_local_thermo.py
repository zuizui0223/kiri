"""ML-v0.10: can native ERA5 resolve the observed local antecedent contrast?

Fixed diagnostic on exact V0.9 strict supported pairs. No new fit, no current
weather as predictors, no local calibrated fog probabilities.
"""
import argparse,json,pathlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scripts.satellite_subgrid_audit import bootstrap_means
from scripts.fresh_global_calendar import blocks

KEYS=["STATION","slot"]
FIELDS=["LATITUDE","LONGITUDE","ELEVATION"]
TL=.0065
DL=.0018
CANDIDATES=["nearest","bilinear","lapse","orography_bilinear"]
OLD=["p_ml_hgb","p_ml_half_hgb","p_ml_logistic","p_satellite"]

def read(path):
    d=pd.read_csv(path,dtype={k:str for k in ["STATION","station_a","station_b","pos_station","neg_station"]},low_memory=False)
    d.slot=pd.to_datetime(d.slot,utc=True,errors="raise")
    return d

def requests(p):
    # The geometry-only weather request has no observed temperature, fog
    # labels or current-time prediction values.
    rows=[]
    for lag,panel in [(1,"lag1"),(3,"two_lag")]:
        q=p[p.panel.eq(panel)]
        if q.empty:continue
        for side in ("a","b"):
            suf="_"+side+"_lag"+str(lag)
            a=q[["station_"+side,"slot"]+[k+suf for k in FIELDS]].rename(
                 columns={"station_"+side:"STATION",**{k+suf:k for k in FIELDS}})
            a["slot"]-=pd.Timedelta(hours=lag)
            rows.append(a)
    q=pd.concat(rows,ignore_index=True).drop_duplicates()
    if q.duplicated(KEYS).any() or not q.slot.dt.year.eq(2021).all():raise ValueError("inconsistent request geometry or year")
    if not np.isfinite(q[FIELDS].to_numpy(float)).all():raise ValueError("bad geometry")
    return q.sort_values(KEYS).reset_index(drop=True)

def plan(parent,out):
    parent=pathlib.Path(parent);out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    info=json.loads((parent/"summary.json").read_text())
    if info["status"]!="retrospective_local_antecedent_information":raise ValueError("wrong V0.9 parent")
    d=read(parent/"strict_antecedent_pairs.csv.gz")
    if (int(d.panel.eq("lag1").sum()),int(d.panel.eq("two_lag").sum()))!=(53,50):
        raise ValueError("V0.9 support replay")
    if d.duplicated(["panel","slot","pos_station","neg_station"]).any():raise ValueError("duplicate archived pairs")
    q=requests(d);q.to_csv(out/"queries.csv.gz",index=False)
    r=dict(status="fixed_local_antecedent_weather_requests",rows=len(q),times=int(q.slot.nunique()),
        stations=int(q.STATION.nunique()),parent_run=49058870933)
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)

def weights(lat,lon,latitude,longitude):
    """Bilinear weights on the native regular global grid, periodic longitude.
    Return native array indices and nonnegative weights. No extrapolation.
    """
    la=np.asarray(latitude,float);lo=np.asarray(longitude,float)
    lat,lon=np.broadcast_arrays(np.asarray(lat,float),np.asarray(lon,float))
    if la.ndim!=1 or lo.ndim!=1 or len(la)<2 or len(lo)<2:raise ValueError("grid shape")
    if not (np.allclose(abs(np.diff(la)),.25) and np.allclose(np.diff(lo),.25) and np.isclose(len(lo)*.25,360)):
        raise ValueError("unexpected native grid")
    if not np.isfinite(lat+lon).all() or np.any((lat<la.min())|(lat>la.max())):raise ValueError("unsupported query")
    order=np.argsort(la);ys=la[order]
    y0=np.clip(np.searchsorted(ys,lat,side="right")-1,0,len(ys)-2)
    fy=(lat-ys[y0])/.25
    x=((lon-lo[0])%360)/.25
    x0=np.floor(x).astype(int)%len(lo);fx=x-np.floor(x)
    iy=np.stack([order[y0],order[y0],order[y0+1],order[y0+1]],axis=-1)
    ix=np.stack([x0,(x0+1)%len(lo),x0,(x0+1)%len(lo)],axis=-1)
    w=np.stack([(1-fy)*(1-fx),(1-fy)*fx,fy*(1-fx),fy*fx],axis=-1)
    if not np.allclose(w.sum(axis=-1),1) or np.any(w < -1e-10):raise ValueError("weight identity")
    return iy,ix,np.clip(w,0,1)

def interpolate(field,iy,ix,w):
    a=np.asarray(field,float)[iy,ix]
    ok=np.all(np.isfinite(a)|(w==0),axis=-1)
    return np.where(ok,np.sum(np.where(w>0,a,0.)*w,axis=-1),np.nan)

def adjust_temperature(t,td,z,ground):
    dz=np.asarray(z,float)-np.asarray(ground,float)
    ok=np.isfinite(dz)&(abs(dz)<=500)
    return np.where(ok,t-TL*dz,np.nan),np.where(ok,td-DL*dz,np.nan)

def extract(planroot,out,shard):
    import xarray as xr
    from scripts.era5_physical_field import SURFACE
    from scripts.surface_thermo_benchmark import FIELDS as SOURCES
    from scripts.era5_station_profiles import grid_index
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=read(pathlib.Path(planroot)/"queries.csv.gz")
    if d.duplicated(KEYS).any() or "fog" in d or not d.slot.dt.year.eq(2021).all():raise ValueError("wrong query file")
    times=sorted(d.slot.unique())[shard::4]
    ds=xr.open_zarr(SURFACE,chunks=None,storage_options={"token":"anon"})
    lat,lon=ds.latitude.values,ds.longitude.values
    selected={}
    for k in ("surface_t_K","surface_td_K"):
        names=[n for n in SOURCES[k] if n in ds and set(ds[n].dims)=={"time","latitude","longitude"}]
        if len(names)!=1 or ds[names[0]].attrs.get("units") not in ("K","kelvin"):
            raise ValueError("surface variable metadata "+k)
        selected[k]=names[0]
    # Optional surface geopotential: only an explicitly named and unit-verified
    # static field is accepted. Do not substitute model-level geopotential.
    oro=[k for k in ("geopotential_at_surface","surface_geopotential","geopotential","z")
         if k in ds and set(ds[k].dims)=={"latitude","longitude"} and ds[k].attrs.get("units") in
         ("m**2 s**-2","m^2 s^-2","m2 s-2","m2 s**-2")]
    ground=ds[oro[0]].transpose("latitude","longitude").values/9.80665 if len(oro)==1 else None
    rows=[];ledger=[]
    for t in times:
        q=d[d.slot.eq(t)].copy()
        rec=dict(slot=pd.Timestamp(t).isoformat(),rows=len(q),status="failed")
        try:
            y,x=grid_index(q.LATITUDE,q.LONGITUDE,lat,lon)
            iy,ix,w=weights(q.LATITUDE,q.LONGITUDE,lat,lon)
            ts=np.datetime64(pd.Timestamp(t).tz_convert(None),"s")
            for k,name in selected.items():
                a=ds[name].sel(time=ts).transpose("latitude","longitude").values
                q["nearest_"+k]=a[y,x]
                q["bilinear_"+k]=interpolate(a,iy,ix,w)
                del a
            q["native_lat"]=lat[y];q["native_lon"]=lon[x]
            if ground is not None:
                g=interpolate(ground,iy,ix,w)
                a,b=adjust_temperature(q.bilinear_surface_t_K,q.bilinear_surface_td_K,q.ELEVATION,g)
                q["orography_bilinear_surface_t_K"]=a;q["orography_bilinear_surface_td_K"]=b
                q["bilinear_ground_m"]=g
            rows.append(q);rec["status"]="ok"
        except Exception as e:rec["error"]=repr(e)
        ledger.append(rec);print(json.dumps(rec),flush=True)
    (out/"ledger.json").write_text(json.dumps(ledger,indent=2))
    if not rows:raise RuntimeError("no actual weather retrieved")
    q=pd.concat(rows,ignore_index=True);q.to_csv(out/"weather.csv.gz",index=False)
    r=dict(shard=shard,planned_times=len(times),success_times=sum(v["status"]=="ok" for v in ledger),
        rows=len(q),orography_field=oro[0] if ground is not None else None)
    (out/"summary.json").write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    if r["success_times"]<.8*len(times):raise RuntimeError("insufficient time acquisition")

def difference_metrics(obs,pred):
    a,b=np.asarray(obs,float),np.asarray(pred,float)
    if len(a)!=len(b) or not len(a) or not np.isfinite(a+b).all():raise ValueError("invalid common support")
    e=b-a;known=abs(a)>.1
    agree=np.where(abs(b)<=.1,.5,(np.sign(a)==np.sign(b)).astype(float))
    rho=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
    return dict(n=len(a),bias=float(e.mean()),mae=float(abs(e).mean()),rmse=float(np.sqrt(np.mean(e*e))),
        observed_rms=float(np.sqrt(np.mean(a*a))),predicted_rms=float(np.sqrt(np.mean(b*b))),
        spearman=float(rho) if np.isfinite(rho) else None,
        informative_observed=int(known.sum()),sign_agreement=float(agree[known].mean()) if known.any() else None)

def add_differences(d,weather,lag):
    z=d.copy()
    fields=[k for k in weather if k not in KEYS+FIELDS]
    for side in ("a","b"):
        suf="_"+side+"_lag"+str(lag)
        w=weather.copy();w.slot+=pd.Timedelta(hours=lag)
        w=w.rename(columns={"STATION":"station_"+side,**{k:k+suf for k in fields+FIELDS}})
        # Coordinates in archived pairs already own these names; validate
        # exact weather query geometry against them, then keep one copy.
        z=z.merge(w,on=["station_"+side,"slot"],how="left",validate="many_to_one",suffixes=("","_request"))
        for k in FIELDS:
            a=k+suf;b=a+"_request"
            ok=z[b].notna()
            if not np.allclose(z.loc[ok,a],z.loc[ok,b],atol=1e-10,rtol=0):raise ValueError("query geometry mismatch")
            z=z.drop(columns=[b])
    for m in ("nearest","bilinear","orography_bilinear"):
        for v in ("t","td"):
            k=m+"_surface_"+v+"_K"
            a=k+"_a_lag"+str(lag);b=k+"_b_lag"+str(lag)
            if a not in z or b not in z:continue
            z[m+"_d"+v+str(lag)]=z[a]-z[b]
    # Fixed within-cell lapse hypothesis. Both endpoints must have the
    # same actual native column, otherwise leave the candidate unresolved.
    a="_a_lag"+str(lag);b="_b_lag"+str(lag)
    same=z["native_lat"+a].eq(z["native_lat"+b])&z["native_lon"+a].eq(z["native_lon"+b])&z["native_lat"+a].notna()
    z["same_native_lag"+str(lag)]=same
    dz=z["ELEVATION"+a]-z["ELEVATION"+b]
    z["lapse_dt"+str(lag)]=(-TL*dz).where(same)
    z["lapse_dtd"+str(lag)]=(-DL*dz).where(same)
    for m in CANDIDATES:
        a=m+"_dt"+str(lag);b=m+"_dtd"+str(lag)
        if a in z and b in z:z[m+"_dD"+str(lag)]=z[a]-z[b]
    return z

def evaluate(parent,planroot,weatherroot,out):
    from scripts.physics_ml_local_challenge import report_pairs
    from scripts.physics_ml_antecedent_local import ranking
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    d=read(pathlib.Path(parent)/"strict_antecedent_pairs.csv.gz")
    req=read(pathlib.Path(planroot)/"queries.csv.gz")
    q=requests(d)
    if len(req)!=len(q) or not req[KEYS].equals(q[KEYS]) or not np.allclose(req[FIELDS],q[FIELDS],rtol=0,atol=1e-10):raise ValueError("plan replay")
    paths=sorted(pathlib.Path(weatherroot).rglob("weather.csv.gz"))
    if len(paths)!=4:raise ValueError("four weather shards required")
    w=pd.concat([read(p) for p in paths],ignore_index=True)
    if w.duplicated(KEYS).any() or not set(zip(w.STATION,w.slot))<=set(zip(req.STATION,req.slot)):raise ValueError("wrong weather keys")
    report=dict(status="local_antecedent_thermodynamic_representability",parent_run=49058870933,
        requested=len(req),weather_rows=len(w),groups={},
        warning="Outcome-conditioned 2021 pairs already inspected. No fit, local reanalysis interpolation is not atmospheric downscaling truth, fixed lapse is hypothetical. Observed weather used only as reference, not deployable predictors. No causal, probability, duration, or fine-grid claim.")
    tables=[]
    for panel,p in d.groupby("panel"):
        z=add_differences(p,w,1)
        if panel=="two_lag":
            z=add_differences(z,w,3)
        z["day"]=z.slot.dt.strftime("%Y-%m-%d")
        z["block"]=blocks(((z.cell_lon+180)%360)-180,z.cell_lat)
        z["obs_dt1"]=z.dT;z["obs_dtd1"]=z.dTd;z["obs_dD1"]=z.dD
        if panel=="two_lag":
            z["obs_cooling"]=z.dCooling;z["obs_moistening"]=z.dMoistening
        needed=["dt1","dtd1","dD1"]
        if panel=="two_lag":needed+=["cooling","moistening"]
        for m in CANDIDATES:
            if panel=="two_lag" and m+"_dt3" in z:
                z[m+"_cooling"]=z[m+"_dt1"]-z[m+"_dt3"]
                z[m+"_moistening"]=z[m+"_dtd1"]-z[m+"_dtd3"]
        avail=[m for m in CANDIDATES if all(m+"_"+k in z for k in needed)]
        # Primary comparison is always nearest/bilinear/lapse; optional
        # orography is separately compared on its own common subset.
        r=dict(parent_pairs=len(p),same_native_lag1=int(z.same_native_lag1.sum()),
            available_candidates=avail,support={},comparisons={})
        report["groups"][panel]=r
        for m in avail:r["support"][m]=int(z[[m+"_"+k for k in needed]].notna().all(axis=1).sum())
        for name,models in [("primary",CANDIDATES[:3]),("with_orography",CANDIDATES)]:
            if not set(models)<=set(avail):continue
            common=[m+"_"+k for m in models+["obs"] for k in needed]
            a=z[z.same_native_lag1&z[common].notna().all(axis=1)].copy()
            if panel=="two_lag":a=a[a.same_native_lag3].copy()
            if not len(a):continue
            r["comparisons"][name]={"n":len(a),"metrics":{}}
            rr=r["comparisons"][name]
            for m in models:
                rr["metrics"][m]={k:difference_metrics(a["obs_"+k],a[m+"_"+k]) for k in needed}
            names=OLD.copy()
            for m in models+["obs"]:
                for k in ("dt1","dD1"):
                    n=m+"_"+k
                    a[n+"_concordance"]=ranking(-a[n],a.y);names.append(n)
            rr["fog_rank"]=report_pairs(a,names,[("p_ml_half_hgb","obs_dt1"),("nearest_dt1","bilinear_dt1"),
                ("lapse_dt1","bilinear_dt1"),("bilinear_dt1","orography_bilinear_dt1")])
        tables.append(z)
        print(json.dumps(dict(panel=panel,**r),allow_nan=False),flush=True)
    pd.concat(tables,ignore_index=True).to_csv(out/"paired_thermodynamics.csv.gz",index=False)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="mode",required=True)
    for mode,fields in [("plan",["parent","out"]),("extract",["planroot","out"]),("evaluate",["parent","planroot","weatherroot","out"])]:
        a=sub.add_parser(mode)
        for k in fields:a.add_argument("--"+k,required=True)
        if mode=="extract":a.add_argument("--shard",type=int,required=True)
    a=p.parse_args();kw=vars(a);m=kw.pop("mode");{"plan":plan,"extract":extract,"evaluate":evaluate}[m](**kw)
